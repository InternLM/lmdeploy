# Copyright (c) OpenMMLab. All rights reserved.
"""Markdown link checker for CI.

Three modes (all read tracked ``*.md`` files via ``git ls-files``):

- ``policy``: fail fork links (``github.com/<owner>/lmdeploy*`` with
  ``<owner> != InternLM``, any scheme/host prefix) and absolute self links
  (``InternLM/lmdeploy/blob|tree/<any-ref>`` — SHA/branch pins included;
  docs must reference current files via relative links). Files listed under
  ``pypi_rendered`` are the mirror image: PyPI renders them as the project
  description, so relative destinations are forbidden there and absolute
  self links are required/allowed. Allowlist lives in
  ``.github/md-link-allowlist.json``.
- ``local``: verify that relative link/image targets exist on disk inside the
  repository, and that ``#anchors`` on ``.md`` targets (and same-page anchors)
  match GitHub-style slugs of ATX headings (``github-slugger`` rules:
  lowercase, punctuation stripped, spaces → ``-``, duplicates suffixed with
  the smallest unused number).
- ``external``: verify that ``http(s)`` URLs respond. Requests are deduped,
  throttled per host and retried with exponential backoff so CI does not get
  rate limited (503) by github.com. Use ``--changed --base <ref>`` to check
  only links added by the diff (incremental mode).
- ``selftest``: run the embedded sanity suite (destination parsing, slug
  rules, policy dual rule, transport parsing, git robustness for space/CJK
  filenames) and exit non-zero on failure. Runs without touching the repo.

Exit code 1 on violations. 5xx failures can be downgraded to warnings with
``--soft-5xx`` (used on PRs; the weekly full run keeps them fatal).
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime, parsedate_to_datetime

REPO_ROOT = subprocess.run(['git', 'rev-parse', '--show-toplevel'],
                           capture_output=True,
                           text=True,
                           check=True).stdout.strip()
CONFIG_FILE = os.path.join(REPO_ROOT, '.github', 'md-link-allowlist.json')
GIT = ['git', '-c', 'core.quotePath=false']  # keep non-ASCII filenames raw

# Scheme/www variants are matched too so fork links cannot hide behind
# ``http://github.com`` or ``www.github.com`` (both render identically on GitHub).
GH_REPO_RE = re.compile(r'^https?://(?:www\.)?github\.com/([^/]+)/([^/#?\s]+)', re.IGNORECASE)
SELF_BLOB_TREE_RE = re.compile(
    r'^https?://(?:www\.)?github\.com/internlm/lmdeploy/(blob|tree)/',
    re.IGNORECASE)  # GitHub owner/repo matching is case-insensitive

# Markdown link destination: angle-bracket form or balanced-paren escaping
# form (CommonMark allows `\(` and one nesting level of raw parentheses).
DEST_PAT = r'(?:<(?P<angle>[^<>]*)>|(?P<dest>(?:\\[()]|[^()\s]|\([^()\s]*\))+))'
TITLE_PAT = r'(?:\s+(?:"[^"]*"|\'[^\']*\'|\([^()]*\)))?'
MD_LINK_RE = re.compile(r'!?\[[^\]]*\]\(\s*' + DEST_PAT + TITLE_PAT + r'\s*\)')
NESTED_MD_LINK_RE = re.compile(
    r'!?\[(?P<text>(?:[^\[\]]|\[[^\[\]]*\])*)\]\(\s*' + DEST_PAT + TITLE_PAT + r'\s*\)')
AUTO_LINK_RE = re.compile(r'<(https?://[^>\s]+)>', re.IGNORECASE)
# bare autolinks are URLs, not paths: restrict to RFC 3986 characters
# (excludes CJK punctuation/letters, emoji and other prose) — markdown link
# destinations stay permissive because they are usually repo file paths.
# re.ASCII keeps IGNORECASE from folding the four non-ASCII code points
# (U+017F, U+0130, U+0131, U+212A) into [A-Za-z], which would over-extend a
# match into an adjacent word.
BARE_URL_RE = re.compile(r'https?://(?:[A-Za-z0-9\-._~!$&\'()*+,;=:@/?#%])+', re.IGNORECASE | re.ASCII)
# GFM also autolinks scheme-less ``www.example.com`` (rendered as
# ``http://www.example.com``); must not be preceded by a word/domain character
WWW_URL_RE = re.compile(r'(?<![\w@.\-])www\.(?:[A-Za-z0-9\-._~!$&\'()*+,;=:@/?#%])+', re.IGNORECASE)
REF_DEF_RE = re.compile(r'^\s{0,3}\[[^\]]+\]:\s*' + DEST_PAT + TITLE_PAT + r'\s*$')
IMG_SRC_RE = re.compile(r'<img[^>]+src=["\']([^"\']+)["\']', re.IGNORECASE)
# ``\shref`` rejects attribute lookalikes such as data-href / xlink:href.
A_HREF_RE = re.compile(r'<a[^>]*?\shref=["\']([^"\']+)["\']', re.IGNORECASE)
HEADING_RE = re.compile(r'^#{1,6}\s+(.*?)(?:\s+#+\s*)?$')

REQUEST_TIMEOUT = 20
RETRY_DELAYS = [2, 4, 8, 16, 30, 60]
PER_HOST_INTERVAL = 2.0  # seconds between requests to the same host; github.com
                         # starts 503-ing anonymous checkers around ~1 rps bursts
USER_AGENT = 'lmdeploy-link-checker'

_locks = {}
_locks_guard = threading.Lock()
_last_request = {}


def make_parser():
    parser = argparse.ArgumentParser('Markdown link checker')
    parser.add_argument(
        'mode', choices=['policy', 'local', 'external', 'selftest'])
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument('--all', action='store_true', help='check all tracked md files')
    scope.add_argument(
        '--changed',
        action='store_true',
        help='check only md files changed vs --base (external mode: only links on added lines)')
    parser.add_argument('--base', default='origin/main', help='base ref for --changed')
    parser.add_argument('--soft-5xx', action='store_true', help='downgrade 5xx failures to warnings')
    parser.add_argument('-v', '--verbose', action='store_true', help='print every checked link')
    return parser


def load_config():
    with open(CONFIG_FILE) as f:
        return json.load(f)


def list_tracked_md():
    out = subprocess.run([*GIT, 'ls-files', '-z', '*.md'],
                         capture_output=True,
                         text=True,
                         check=True,
                         cwd=REPO_ROOT).stdout
    return [os.path.join(REPO_ROOT, p) for p in out.split('\0') if p]


def changed_md_files(base):
    out = subprocess.run([*GIT, 'diff', '--name-only', '-z', '--diff-filter=ACMR',
                          f'{base}...HEAD', '--', '*.md'],
                         capture_output=True,
                         text=True,
                         check=True,
                         cwd=REPO_ROOT).stdout
    return [os.path.join(REPO_ROOT, p) for p in out.split('\0') if p]


def added_lines_by_file(base):
    """Map file -> set of line numbers added by the diff vs base."""
    out = subprocess.run([*GIT, 'diff', '-U0', '--no-color', f'{base}...HEAD', '--', '*.md'],
                         capture_output=True,
                         text=True,
                         check=True,
                         cwd=REPO_ROOT).stdout
    result = {}
    lineno = 0
    for line in out.splitlines():
        if line.startswith('+++ b/'):
            # git appends a TAB after names containing spaces
            path = os.path.join(REPO_ROOT, line[6:].removesuffix('\t'))
            result.setdefault(path, set())
        elif line.startswith('@@'):
            match = re.search(r'\+(\d+)', line)
            lineno = int(match.group(1)) if match else 0
        elif line.startswith('+') and not line.startswith('+++'):
            result.setdefault(path, set()).add(lineno)
            lineno += 1
        elif not line.startswith('-'):
            lineno += 1
    return result


def md_code_spans_stripped(line):
    return re.sub(r'`[^`]*`', ' ', line)


MD_ESCAPES_RE = re.compile(r'\\([!"#$%&\'()*+,\-./:;<=>?@\[\\\]^_`{|}~])')


def dest_of(match):
    """Markdown destination: angle brackets dropped, backslash escapes
    (``\\(`` -> ``(``) resolved."""
    value = match.group('angle')
    if value is None:
        value = match.group('dest') or ''
    return MD_ESCAPES_RE.sub(r'\1', value.strip())


def trim_bare_url(url):
    """GFM trims trailing prose punctuation and unbalanced closing parens from
    bare autolinks (the characters themselves are legal URLs)."""
    url = url.rstrip('?!.,;:*~_\'"')
    while url.endswith(')') and url.count('(') < url.count(')'):
        url = url[:-1]
    return url


def md_code_spans_unwrapped(line):
    """Remove backticks but keep the code text (GitHub heading slugs are
    computed on the rendered text)."""
    return re.sub(r'`([^`]*)`', r'\1', line)


def md_heading_text(line):
    """Rendered text of an ATX heading: code spans contribute their content,
    links their visible text, images nothing (alt text is an attribute).

    Applied until a fixpoint: a badge like ``[![alt](img)](url)`` renders as
    a link whose only content is an image, i.e. no text at all — so
    ``## Quick Start [![Open In Colab](...)`` slugs to ``quick-start-`` on
    GitHub.
    """
    text = md_code_spans_unwrapped(line)
    prev = None
    while prev != text:
        prev = text
        text = re.sub(r'!\[[^\]]*\]\([^)]*\)', '', text)
        text = re.sub(r'\[([^\]]*)\]\([^)]*\)', r'\1', text)
    return text


def github_slug(heading_text):
    """Approximate github-slugger: lowercase, drop punctuation (CJK kept),
    every space becomes a hyphen — without trimming, so trailing spaces
    (e.g. left by image removal) surface as trailing hyphens."""
    slug = re.sub(r'[^\w\- ]+', '', heading_text.lower())
    return slug.replace(' ', '-')


def md_heading_slugs(path):
    """Set of GitHub anchor slugs of all ATX headings of a markdown file."""
    # GitHub picks base slug or base-N with the smallest free suffix, so
    # literal `-1` headings reserve those names too
    used, slugs = set(), set()
    fence = False
    with open(path, encoding='utf-8') as f:
        for line in f:
            stripped = line.strip()
            if stripped.startswith('```') or stripped.startswith('~~~'):
                fence = not fence
                continue
            if fence:
                continue
            match = HEADING_RE.match(md_heading_text(stripped))
            if not match:
                continue
            base = github_slug(match.group(1))
            if not base:
                continue
            slug, n = base, 1
            while slug in used:
                slug = f'{base}-{n}'
                n += 1
            used.add(slug)
            slugs.add(slug)
    return slugs


def iter_md_links(path):
    """Yield (lineno, url) for every link-like URL in a markdown file.

    Skips fenced code blocks. Collects markdown inline links/images, autolinks, reference definitions and html <img
    src>.
    """
    with open(path, encoding='utf-8') as f:
        lines = f.readlines()
    fence = False
    for no, line in enumerate(lines, 1):
        stripped = line.strip()
        if stripped.startswith('```') or stripped.startswith('~~~'):
            fence = not fence
            continue
        if fence:
            continue
        line = md_code_spans_stripped(line)
        spans = []
        for match in NESTED_MD_LINK_RE.finditer(line):
            spans.append(match.span())
            url = dest_of(match)
            if url:
                yield no, url
            # badges nest images in the link text: check both destinations
            for inner in MD_LINK_RE.finditer(match.group('text')):
                url = dest_of(inner)
                if url:
                    yield no, url
        for match in AUTO_LINK_RE.finditer(line):
            spans.append(match.span())
            yield no, match.group(1).strip()
        match = REF_DEF_RE.match(line)
        if match:
            spans.append(match.span())
            url = dest_of(match)
            if url:
                yield no, url
        for match in IMG_SRC_RE.finditer(line):
            spans.append(match.span())
            yield no, match.group(1).strip()
        for match in A_HREF_RE.finditer(line):
            spans.append(match.span())
            yield no, match.group(1).strip()
        # GFM renders bare URLs as links; they must hit the external audit
        # and the fork/self policy too
        for match in BARE_URL_RE.finditer(line):
            if any(start <= match.start() < end for start, end in spans):
                continue
            spans.append(match.span())
            yield no, trim_bare_url(match.group(0))
        for match in WWW_URL_RE.finditer(line):
            if any(start <= match.start() < end for start, end in spans):
                continue
            spans.append(match.span())
            yield no, 'http://' + trim_bare_url(match.group(0))


def is_external(url):
    return bool(re.match(r'^https?://', url, re.IGNORECASE))


def is_skipped_external(url, patterns):
    if '{' in url or '}' in url:  # template placeholders, e.g. {server_ip}
        return True
    host = urllib.parse.urlparse(url).netloc
    if re.search(r'(localhost|0\.0\.0\.0|127\.0\.0\.1)', host, re.IGNORECASE):
        return True
    # Extraction is case-insensitive (mixed-case GitHub links are legal), so
    # the ignore/allowlist patterns must match case-insensitively too.
    return any(re.search(p, url, re.IGNORECASE) for p in patterns)


def policy_check(files, allow_patterns, pypi_rendered=()):
    pypi = {p.replace(os.sep, '/') for p in pypi_rendered}
    problems = []
    for path in files:
        rel = os.path.relpath(path, REPO_ROOT).replace(os.sep, '/')
        is_pypi = rel in pypi
        for no, url in iter_md_links(path):
            if not is_external(url):
                if is_pypi and not (url.startswith('#') or url.startswith('mailto:')):
                    problems.append((rel, no, url,
                                     'PyPI-rendered file: relative link breaks on pypi.org, use an absolute URL'))
                continue
            if '{' in url:
                continue
            if any(re.search(p, url, re.IGNORECASE) for p in allow_patterns):
                continue
            if not is_pypi and SELF_BLOB_TREE_RE.match(url):
                # PyPI-rendered files must be absolute; everywhere else the
                # relative form is the rule
                problems.append((rel, no, url,
                                 'self repo blob/tree link: use a relative link to the current file'))
            else:
                match = GH_REPO_RE.match(url)
                if match and match.group(2).lower().startswith('lmdeploy') \
                        and match.group(1).lower() != 'internlm':
                    problems.append((rel, no, url, 'fork link instead of InternLM/lmdeploy'))
    return problems


def local_check(files):
    problems = []
    slug_cache = {}

    def slugs_of(target):
        if target not in slug_cache:
            slug_cache[target] = md_heading_slugs(target)
        return slug_cache[target]

    for path in files:
        home = os.path.dirname(path)
        for no, url in iter_md_links(path):
            if is_external(url) or re.match(r'^(mailto:|tel:|data:|javascript:)', url):
                continue
            base, frag = url.split('#', 1) if '#' in url else (url, '')
            base = urllib.parse.unquote(base).strip()
            frag = urllib.parse.unquote(frag).strip()
            base = base.split('?', 1)[0]  # blob-view query strings, e.g. ?plain=1
            if not base:
                # same-page anchor
                if frag and frag not in slugs_of(path):
                    problems.append((os.path.relpath(path, REPO_ROOT), no, url,
                                     'anchor not found in same file'))
                continue
            if not base or '{' in base:
                continue
            if base.startswith('/'):
                target = os.path.normpath(os.path.join(REPO_ROOT, base.lstrip('/')))
            else:
                target = os.path.normpath(os.path.join(home, base))
            target = os.path.abspath(target)
            if not (target == REPO_ROOT or target.startswith(REPO_ROOT + os.sep)):
                # links leaving the repo 404 on GitHub even when the path
                # happens to exist on a dev disk
                problems.append((os.path.relpath(path, REPO_ROOT), no, url,
                                 'relative target escapes repo root'))
                continue
            if not os.path.exists(target):
                problems.append((os.path.relpath(path, REPO_ROOT), no, url, 'relative target not found'))
                continue
            if frag and target.lower().endswith('.md') and os.path.isfile(target):
                if frag not in slugs_of(target):
                    problems.append((os.path.relpath(path, REPO_ROOT), no, url,
                                     f'anchor not found in {os.path.relpath(target, REPO_ROOT)}'))
    return problems


def _throttle(host):
    with _locks_guard:
        lock = _locks.setdefault(host, threading.Lock())
    with lock:
        wait = _last_request.get(host, 0) + PER_HOST_INTERVAL - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last_request[host] = time.monotonic()


def parse_retry_after(raw):
    """``Retry-After`` is seconds or an HTTP-date; return a delay in seconds.

    Capped at 120s so a bogus header cannot stall CI.
    """
    if not raw:
        return None
    try:
        return min(120.0, max(0.0, float(raw)))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(raw)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return min(120.0, max(0.0, (when - datetime.now(timezone.utc)).total_seconds()))


def fetch_status(url):
    headers = {
        'User-Agent': USER_AGENT,
        'Accept': 'text/html,application/xhtml+xml,application/json;q=0.9,*/*;q=0.8',
        'Accept-Encoding': 'gzip, deflate',
    }
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT) as resp:
            return resp.status, None
    except urllib.error.HTTPError as e:
        raw = e.headers.get('Retry-After') if e.headers else None
        return e.code, parse_retry_after(raw)
    except (urllib.error.URLError, OSError, ValueError) as e:
        return None, str(e)


def check_url(url, soft_5xx):
    """Return (status, hard_fail).

    status None means transport error.
    """
    host = urllib.parse.urlparse(url).netloc
    retry_after = None
    for attempt, delay in enumerate([0] + RETRY_DELAYS):
        if delay:
            time.sleep(max(delay, retry_after or 0))
        _throttle(host)
        status, detail = fetch_status(url)
        if isinstance(status, int) and 200 <= status < 300:
            return status, False
        # 403 gets one courtesy retry: GitHub's asset CDN intermittently 403s
        # anonymous GETs; a genuinely forbidden link still fails on attempt 2
        retryable = status is None or status == 429 or status >= 500 \
            or (status == 403 and attempt == 0)
        if retryable and attempt < len(RETRY_DELAYS):
            retry_after = detail if isinstance(detail, float) else None
            continue
        if isinstance(status, int) and status >= 500 and soft_5xx:
            return status, False
        return status, True
    return status, not (soft_5xx and isinstance(status, int) and status >= 500)


def external_check(files, added_lines, ignore_patterns, soft_5xx, verbose):
    tasks = []  # (display, lineno, url)
    for path in files:
        display = os.path.relpath(path, REPO_ROOT)
        for no, url in iter_md_links(path):
            if not is_external(url):
                continue
            if added_lines is not None and no not in added_lines.get(path, set()):
                continue
            if is_skipped_external(url, ignore_patterns):
                continue
            tasks.append((display, no, url))
    # dedupe, keep first occurrence for reporting
    seen, unique = set(), []
    for display, no, url in tasks:
        if url in seen:
            continue
        seen.add(url)
        unique.append((display, no, url))
    print(f'checking {len(unique)} unique external links '
          f'({len(tasks)} occurrences)...')

    problems, warnings = [], []
    checked = 0

    def run(task):
        display, no, url = task
        status, hard = check_url(url, soft_5xx)
        return display, no, url, status, hard

    with ThreadPoolExecutor(max_workers=8) as pool:
        for display, no, url, status, hard in pool.map(run, unique):
            checked += 1
            if checked % 50 == 0 or verbose:
                print(f'[{checked}/{len(unique)}] {status} {url}')
            if isinstance(status, int) and 200 <= status < 300:
                continue
            if status is None:
                problems.append((display, no, url, 'request failed'))
            elif hard:
                problems.append((display, no, url, f'HTTP {status}'))
            else:
                warnings.append((display, no, url, f'HTTP {status}'))
    return problems, warnings


def report(kind, problems, level='error'):
    if not problems:
        return
    print(f'\n{kind} ({len(problems)}):')
    for file, no, url, why in problems:
        print(f'::{level} file={file},line={no}::{why} -> {url}')


def run_selftest():
    """Embedded sanity suite: every case here is a regression test for a
    bug actually found in review or development of this checker."""
    global REPO_ROOT
    failures = []

    def check(name, cond, detail=''):
        if cond:
            print(f'PASS {name}')
        else:
            failures.append(name)
            print(f'FAIL {name} {detail}')

    def links_of(text):
        path = os.path.join(tempfile.mkdtemp(dir=REPO_ROOT), 'case.md')
        with open(path, 'w', encoding='utf-8') as f:
            f.write(text)
        try:
            return [u for _, u in iter_md_links(path)]
        finally:
            shutil.rmtree(os.path.dirname(path), ignore_errors=True)

    def slugs_of(text):
        path = os.path.join(tempfile.mkdtemp(dir=REPO_ROOT), 'case.md')
        with open(path, 'w', encoding='utf-8') as f:
            f.write(text)
        try:
            return md_heading_slugs(path)
        finally:
            shutil.rmtree(os.path.dirname(path), ignore_errors=True)

    # -- destination parsing ------------------------------------------------
    check('balanced parens kept',
          links_of('[w](https://en.wikipedia.org/wiki/Markdown_(markup_language))') ==
          ['https://en.wikipedia.org/wiki/Markdown_(markup_language)'])
    check('markdown escapes resolved',
          links_of('[e](https://example.org/Topic_\\(detail\\))') ==
          ['https://example.org/Topic_(detail)'])
    check('empty destination dropped without crash',
          links_of('[same](<>) [x](b.md)') == ['b.md'])
    check('nested badge checks both destinations',
          links_of('[![a](i.png)](LICENSE)') == ['LICENSE', 'i.png'])
    check('ref defs: angle + title forms',
          links_of('[r1]: <b.md>\n[r2]: b.md "T"\n') == ['b.md', 'b.md'])
    check('raw html anchor extracted',
          links_of('<A HREF="guide.md">guide</A>') == ['guide.md'])
    check('uppercase scheme and host extracted',
          links_of('<A HREF="HTTPS://GitHub.com/Other/lmdeploy">fork</A>') ==
          ['HTTPS://GitHub.com/Other/lmdeploy'])
    check('uppercase github host classified',
          GH_REPO_RE.match('HTTPS://GitHub.com/Other/lmdeploy') is not None)

    # -- bare / www autolinks ----------------------------------------------
    check('bare url stops at CJK letters',
          links_of('见 https://x.io/a参见') == ['https://x.io/a'])
    check('bare url trailing ascii punct trimmed',
          links_of('去 https://x.io/a.txt. 走') == ['https://x.io/a.txt'])
    check('bare url paren balanced',
          links_of('(https://x.io/a_(b))') == ['https://x.io/a_(b)'])
    check('www autolink normalized',
          links_of('用 www.shields.io 测') == ['http://www.shields.io'])

    # -- heading slugs -------------------------------------------------------
    check('slug cjk kept', '支持的模型' in slugs_of('## 支持的模型\n'))
    check('slug image contributes nothing (review case)',
          slugs_of('## Quick Start [![Open In Colab](i.svg)](u)\n') == {'quick-start-'})
    check('slug link contributes visible text',
          slugs_of('## [Install](x)\n') == {'install'})
    check('slug reservation skips literal -1',
          slugs_of('# Foo\n# Foo-1\n# Foo\n') == {'foo', 'foo-1', 'foo-2'})
    check('slug code span unwrapped',
          slugs_of('## Use `pipeline` here\n') == {'use-pipeline-here'})

    # -- policy dual rule ----------------------------------------------------
    config = load_config()
    allow = [p['pattern'] for p in config.get('policy_allow', [])]
    readme = os.path.join(REPO_ROOT, 'README.md')
    jetson = next(p for p in allow if 'LMDeploy-Jetson' in p)
    check('jetson allowlist stops at repository boundary',
          re.search(jetson, 'https://github.com/BestAnHongjun/LMDeploy-Jetson/') is not None
          and re.search(jetson, 'https://github.com/BestAnHongjun/LMDeploy-Jetson-malware') is None)
    readme_probs = policy_check([readme], allow, ['README.md'])
    check('pypi dual rule on real README: absolute badge exempt, no relative left',
          readme_probs == [], readme_probs)
    fixture = os.path.join(tempfile.mkdtemp(dir=REPO_ROOT), 'case.md')
    with open(fixture, 'w', encoding='utf-8') as f:
        f.write('[r](docs/en/faq.md) [f](https://github.com/evil/lmdeploy/x) '
                '[a](https://github.com/internlm/lmdeploy/blob/main/z.py) '
                '[lic](https://github.com/InternLM/lmdeploy/tree/main/LICENSE)\n')
    rel = os.path.relpath(fixture, REPO_ROOT).replace(os.sep, '/')
    probs = policy_check([fixture], allow, [rel])
    kinds = sorted(w for *_, w in probs)
    check('pypi fixture: relative + fork flagged, self-absolute exempt',
          len(probs) == 2 and 'PyPI-rendered' in kinds[0] and 'fork' in kinds[1], kinds)
    shutil.rmtree(os.path.dirname(fixture), ignore_errors=True)
    case = os.path.join(tempfile.mkdtemp(dir=REPO_ROOT), 'case.md')
    with open(case, 'w', encoding='utf-8') as f:
        f.write('[a](https://github.com/internlm/lmdeploy/blob/main/z.py) '
                '[b](https://github.com/INTERNLM/LMDEPLOY/tree/main/y)\n')
    probs = policy_check([case], allow, [])
    check('mixed-case self links: no fork false-positive, self rule hits',
          not any('fork' in w for *_, w in probs)
          and sum('self repo' in w for *_, w in probs) == 2, probs)
    shutil.rmtree(os.path.dirname(case), ignore_errors=True)

    # -- local resolution ----------------------------------------------------
    workdir = tempfile.mkdtemp(dir=REPO_ROOT)
    # the escape probe lives in a fresh TemporaryDirectory OUTSIDE the repo,
    # so a local run can never overwrite or remove an existing file
    with tempfile.TemporaryDirectory() as outside_dir:
        outside = os.path.join(outside_dir, 'selftest_probe.md')
        with open(outside, 'w', encoding='utf-8') as f:
            f.write('x')
        a = os.path.join(workdir, 'a.md')
        with open(a, 'w', encoding='utf-8') as f:
            f.write(f'[esc]({os.path.relpath(outside, workdir)}) '
                    f'[q](../README.md?plain=1) [bad](NOPE.md)\n')
        probs = local_check([a])
        check('escape-root flagged even with existing out-of-repo file',
              len(probs) == 2 and any('escapes repo root' in w for *_, w in probs)
              and any('NOPE.md' in u for *_, u, _ in probs), probs)
    shutil.rmtree(workdir, ignore_errors=True)

    # -- transport parsing ---------------------------------------------------
    check('retry-after seconds', parse_retry_after('30') == 30.0)
    check('retry-after capped', parse_retry_after('999') == 120.0)
    check('retry-after garbage is None', parse_retry_after('soon') is None)
    stamp = format_datetime(datetime.now(timezone.utc) + timedelta(seconds=45))
    value = parse_retry_after(stamp)
    check('retry-after http-date', value is not None and 40 <= value <= 45, value)

    # -- git robustness: space + CJK filenames -------------------------------
    saved_root, selftest_failed = REPO_ROOT, False
    try:
        with tempfile.TemporaryDirectory(prefix='lmdeploy-selftest-') as repo:
            def git(*args):
                subprocess.run([*GIT, *args], cwd=repo, capture_output=True,
                               text=True, check=True)

            git('init', '-q')
            git('config', 'user.email', 'selftest@example.com')
            git('config', 'user.name', 'selftest')
            for name in ('a b.md', '安装.md', 'README.md'):
                with open(os.path.join(repo, name), 'w', encoding='utf-8') as f:
                    f.write('# base\n')
            git('add', '.')
            git('commit', '-qm', 'base')
            with open(os.path.join(repo, 'a b.md'), 'a', encoding='utf-8') as f:
                f.write('[x](README.md)\nhttps://github.com/evil/lmdeploy/x\n')
            with open(os.path.join(repo, '安装.md'), 'a', encoding='utf-8') as f:
                f.write('[y](README.md)\n')
            git('add', '.')
            git('commit', '-qm', 'change')

            REPO_ROOT = repo
            files = changed_md_files('HEAD~1')
            check('changed files: space + CJK names raw',
                  sorted(os.path.basename(f) for f in files) == ['a b.md', '安装.md'],
                  files)
            lines = added_lines_by_file('HEAD~1')
            check('added lines mapped for space-name file',
                  lines.get(os.path.join(repo, 'a b.md')) == {2, 3}, lines)
            check('added lines mapped for CJK file',
                  lines.get(os.path.join(repo, '安装.md')) == {2}, lines)
            probs = local_check(files)
            check('local check follows renamed-context paths', not probs, probs)
            probs = policy_check(files, allow, [])
            check('bare fork url on added line flagged',
                  len(probs) == 1 and 'evil/lmdeploy' in probs[0][2], probs)
    except (subprocess.CalledProcessError, OSError) as exc:
        selftest_failed = True
        check('git scratch repo flow', False, str(exc))
    finally:
        REPO_ROOT = saved_root

    print(f'\nselftest: {"FAILED" if failures or selftest_failed else "all passed"} '
          f'({len(failures)} failure(s))')
    return 1 if failures or selftest_failed else 0


def main():
    args = make_parser().parse_args()
    if args.mode == 'selftest':
        return run_selftest()

    config = load_config()

    if args.all:
        files = list_tracked_md()
    elif args.changed:
        files = changed_md_files(args.base)
    else:
        print('one of --all / --changed is required', file=sys.stderr)
        return 2
    print(f'{args.mode}: {len(files)} md file(s)')

    if args.mode == 'policy':
        patterns = [p['pattern'] for p in config.get('policy_allow', [])]
        pypi = [p['path'] for p in config.get('pypi_rendered', [])]
        problems = policy_check(files, patterns, pypi)
        report('policy', problems)
        return 1 if problems else 0

    if args.mode == 'local':
        problems = local_check(files)
        report('local', problems)
        return 1 if problems else 0

    ignore = [p['pattern'] for p in config.get('external_ignore', [])]
    added_lines = added_lines_by_file(args.base) if args.changed else None
    problems, warnings = external_check(files, added_lines, ignore,
                                        args.soft_5xx, args.verbose)
    report('external warnings', warnings, 'warning')
    report('external', problems)
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main())
