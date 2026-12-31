# Copyright (c) OpenMMLab. All rights reserved.
import dataclasses
import json
import os
import uuid
from typing import Any, Literal

from mmengine import Registry

from lmdeploy.archs import get_model_arch
from lmdeploy.utils import get_logger

logger = get_logger('lmdeploy')
MODELS = Registry('model', locations=['lmdeploy.model'])


def random_uuid() -> str:
    """Return a random uuid."""
    return str(uuid.uuid4().hex)


def get_text(content: str | list[dict]):
    """Within the OpenAI API, the content field may be specified as either a
    string or a list of ChatCompletionContentPartTextParam (defined in openai).

    When a list is provided, lmdeploy selects the first element to incorporate into the chat template, as the manner in
    which OpenAI processes lists is not explicitly defined.
    """

    if isinstance(content, str):
        return content
    return content[0]['text']


@dataclasses.dataclass
class ChatTemplateConfig:
    """Parameters for chat template.

    Args:
        model_name: the name of the deployed model. Determine which chat template will be applied.
            All the chat template names: ``lmdeploy list``
        system: begin of the system prompt.
        meta_instruction: system prompt.
        eosys: end of the system prompt.
        user: begin of the user prompt.
        eoh: end of the user prompt.
        assistant: begin of the assistant prompt.
        eoa: end of the assistant prompt.
        tool: begin of the tool prompt.
        eotool: end of the tool prompt.
        capability: the capability of the model, one of
            ``'completion'``, ``'infilling'``, ``'chat'``, ``'python'``.
            Default to None.
        stop_words: list of stop words. Default to None.
    """

    model_name: str
    model_path: str | None = None
    system: str | None = None
    meta_instruction: str | None = None
    eosys: str | None = None
    user: str | None = None
    eoh: str | None = None
    assistant: str | None = None
    eoa: str | None = None
    tool: str | None = None
    eotool: str | None = None
    separator: str | None = None
    capability: Literal['completion', 'infilling', 'chat', 'python'] | None = None
    stop_words: list[str] | None = None

    def chat_template(self, trust_remote_code: bool = False):
        attrs = {key: value for key, value in dataclasses.asdict(self).items() if value is not None}
        attrs.pop('model_name', None)
        if self.model_name in MODELS.module_dict.keys():
            model = MODELS.get(self.model_name)(**attrs, trust_remote_code=trust_remote_code)
        else:
            logger.warning(f'Could not find {self.model_name} in registered models. '
                           f'Register {self.model_name} using the BaseChatTemplate.')
            model = BaseChatTemplate(**attrs, trust_remote_code=trust_remote_code)
        return model

    def to_json(self, file_path=None):
        """Convert the dataclass instance to a JSON formatted string and
        optionally save to a file."""
        json_str = json.dumps(dataclasses.asdict(self), ensure_ascii=False, indent=4)
        if file_path:
            with open(file_path, 'w', encoding='utf-8') as file:
                file.write(json_str)
        return json_str

    @classmethod
    def from_json(cls, file_or_string):
        """Construct a dataclass instance from a JSON file or JSON string."""
        try:
            # Try to open the input_data as a file path
            with open(file_or_string, encoding='utf-8') as file:
                json_data = file.read()
        except FileNotFoundError:
            # If it's not a file path, assume it's a JSON string
            json_data = file_or_string
        except OSError:
            # If it's not a file path and not a valid JSON string, raise error
            raise ValueError('Invalid input. Must be a file path or a valid JSON string.')
        json_data = json.loads(json_data)
        if json_data.get('model_name', None) is None:
            json_data['model_name'] = random_uuid()
        if json_data['model_name'] not in MODELS.module_dict.keys():
            MODELS.register_module(json_data['model_name'], module=BaseChatTemplate)
        return cls(**json_data)


@MODELS.register_module(name='base')
class BaseChatTemplate:
    """Base Chat template."""

    def prepare_multimodal_messages(self, messages: list[dict]) -> list[dict]:
        """Prepare message order before rendering and collecting media."""
        return messages

    def __init__(self,
                 system='',
                 meta_instruction='',
                 eosys='',
                 user='',
                 eoh='',
                 assistant='',
                 eoa='',
                 separator='',
                 tool='',
                 eotool='',
                 capability='chat',
                 stop_words=None,
                 **kwargs):
        self.system = system
        self.meta_instruction = meta_instruction
        self.user = user
        self.eoh = eoh
        self.eoa = eoa
        self.separator = separator
        self.eosys = eosys
        self.assistant = assistant
        self.tool = tool
        self.eotool = eotool
        self.stop_words = stop_words
        self.capability = capability

    def get_prompt(self, prompt):
        """Return the prompt that is concatenated with other elements in the
        chat template.

        Args:
            prompt (str): user's input prompt
        Returns:
            str: the concatenated prompt
        """
        if self.capability == 'completion':
            return prompt
        # None is different from ''
        if self.meta_instruction is not None:
            return f'{self.system}{self.meta_instruction}{self.eosys}' \
                f'{self.user}{prompt}{self.eoh}' \
                f'{self.assistant}'
        return f'{self.user}{prompt}{self.eoh}{self.assistant}'

    def messages2prompt(self, messages, **kwargs):
        """Return the prompt that is concatenated with other elements in the
        chat template.

        Args:
            messages (str | list): user's input prompt
        Returns:
            str: the concatenated prompt
        """
        if isinstance(messages, str):
            return self.get_prompt(messages)
        box_map = dict(user=self.user, assistant=self.assistant, system=self.system, tool=self.tool)
        eox_map = dict(user=self.eoh, assistant=self.eoa + self.separator, system=self.eosys, tool=self.eotool)
        ret = ''
        if self.meta_instruction is not None:
            if len(messages) and messages[0]['role'] != 'system':
                ret += f'{self.system}{self.meta_instruction}{self.eosys}'
        for message in messages:
            role = message['role']
            content = get_text(message['content'])
            ret += f'{box_map[role]}{content}{eox_map[role]}'
        if len(messages) and messages[-1]['role'] == 'assistant':
            if len(eox_map['assistant']) > 0:
                return ret[:-len(eox_map['assistant'])]  # prefix of response
            return ret
        ret += f'{self.assistant}'
        return ret

    @classmethod
    def match(cls, model_path: str, **kwargs) -> str | None:
        """Return the model_name that was registered to MODELS.

        Args:
            model_path (str): the model path used for matching.
        """
        return None


@MODELS.register_module(name='cogvlm')
class CogVLM(BaseChatTemplate):
    """Chat template of CogVLM model."""

    def __init__(self,
                 meta_instruction='',
                 eosys='',
                 user='Question: ',
                 separator='\n',
                 eoh=' ',
                 assistant='Answer:',
                 eoa='</s>',
                 stop_words=['</s>'],
                 **kwargs):
        super().__init__(meta_instruction=meta_instruction,
                         eosys=eosys,
                         user=user,
                         eoh=eoh,
                         separator=separator,
                         assistant=assistant,
                         eoa=eoa,
                         stop_words=stop_words,
                         **kwargs)

    @classmethod
    def match(cls, model_path: str, **kwargs) -> str | None:
        """Return the model_name that was registered to MODELS.

        Args:
            model_path (str): the model path used for matching.
        """
        path = model_path.lower()
        if 'cogvlm' in path and 'cogvlm2' not in path:
            return 'cogvlm'


@MODELS.register_module(name='vicuna')
class Vicuna(BaseChatTemplate):
    """Chat template of vicuna model."""

    def __init__(
            self,
            meta_instruction="""A chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the user's questions.""",  # noqa: E501
            eosys=' ',
            user='USER: ',
            eoh=' ',
            assistant='ASSISTANT: ',
            eoa='</s>',
            stop_words=['</s>'],
            **kwargs):
        super().__init__(meta_instruction=meta_instruction,
                         eosys=eosys,
                         user=user,
                         eoh=eoh,
                         assistant=assistant,
                         eoa=eoa,
                         stop_words=stop_words,
                         **kwargs)

    def get_prompt(self, prompt):
        if self.capability == 'chat':
            return super().get_prompt(prompt)[:-1]
        return super().get_prompt(prompt)

    def messages2prompt(self, messages, **kwargs):
        if isinstance(messages, str):
            return self.get_prompt(messages)
        prompt = super().messages2prompt(messages, **kwargs)
        if len(messages) and messages[-1]['role'] == 'assistant':
            return prompt
        return prompt[:-1]

    @classmethod
    def match(cls, model_path: str, **kwargs) -> str | None:
        """Return the model_name that was registered to MODELS.

        Args:
            model_path (str): the model path used for matching.
        """
        path = model_path.lower()
        if 'vicuna' in path and 'llava' not in path:
            return 'vicuna'
        if 'wizardlm' in path:
            return 'wizardlm'


@MODELS.register_module(name='llava-v1')
class Llavav1(Vicuna):
    """Chat template of llava-v1 model."""

    def __init__(
            self,
            meta_instruction="""A chat between a curious human and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the human's questions.""",  # noqa: E501
            **kwargs):
        super().__init__(meta_instruction=meta_instruction, **kwargs)

    @classmethod
    def match(cls, model_path: str, **kwargs) -> str | None:
        """Return the model_name that was registered to MODELS.

        Args:
            model_path (str): the model path used for matching.
        """
        path = model_path.lower()
        if 'llava' in path and 'v1' in path and 'v1.6-34b' not in path \
                and 'mistral' not in path:
            return 'llava-v1'
        elif 'llava-1.5' in path:
            return 'llava-v1'


@MODELS.register_module(name='llama2')
class Llama2(BaseChatTemplate):
    """Chat template of LLaMA2 model."""

    def __init__(
            self,
            system='[INST] <<SYS>>\n',
            meta_instruction="""\
You are a helpful, respectful and honest assistant. Always answer as helpfully as possible, while being safe. Your answers should not include any harmful, unethical, racist, sexist, toxic, dangerous, or illegal content. Please ensure that your responses are socially unbiased and positive in nature.

If a question does not make any sense, or is not factually coherent, explain why instead of answering something not correct. If you don't know the answer to a question, please don't share false information.""",  # noqa: E501
            eosys='\n<</SYS>>\n\n',
            assistant=' [/INST] ',
            eoa='</s>',
            separator='<s>[INST] ',
            session_len=4096,
            **kwargs):
        super().__init__(system=system,
                         meta_instruction=meta_instruction,
                         eosys=eosys,
                         assistant=assistant,
                         eoa=eoa,
                         separator=separator,
                         session_len=session_len,
                         **kwargs)

    @classmethod
    def match(cls, model_path: str, **kwargs) -> str | None:
        """Return the model_name that was registered to MODELS.

        Args:
            model_path (str): the model path used for matching.
        """
        if 'llama-2' in model_path.lower() or 'llama2' in model_path.lower():
            return 'llama2'


@MODELS.register_module(name='codellama')
class CodeLlama(Llama2):

    def __init__(self, meta_instruction='', suffix_first=False, stop_words=None, **kwargs):
        super().__init__(meta_instruction=meta_instruction, stop_words=stop_words, **kwargs)
        caps = ['completion', 'infilling', 'chat', 'python']
        assert self.capability in caps, \
            f'{self.capability} is not supported. ' \
            f'The supported capabilities are: {caps}'
        self.meta_instruction = meta_instruction
        self.suffix_first = suffix_first
        self.stop_words = stop_words
        if self.capability == 'infilling':
            if self.stop_words is None:
                self.stop_words = ['<EOT>']

    def get_prompt(self, prompt):
        if self.capability == 'infilling':
            return self._infill_prompt(prompt)
        elif self.capability == 'chat':
            return super().get_prompt(prompt)
        else:  # python speicalist
            return prompt

    def _infill_prompt(self, prompt):
        prefix, suffix = prompt.split('<FILL>')
        if self.suffix_first:
            # format as "<PRE> <SUF>{suf} <MID> {pre}"
            prompt = f'<PRE> <SUF>{suffix} <MID> {prefix}'
        else:
            # format as "<PRE> {pre} <SUF>{suf} <MID>"
            prompt = f'<PRE> {prefix} <SUF>{suffix} <MID>'
        return prompt

    @classmethod
    def match(cls, model_path: str, **kwargs) -> str | None:
        """Return the model_name that was registered to MODELS.

        Args:
            model_path (str): the model path used for matching.
        """
        if 'codellama' in model_path.lower():
            return 'codellama'


@MODELS.register_module(name='chatglm')
class ChatGLM2(BaseChatTemplate):

    def __init__(self, user='问：', eoh='\n\n', assistant='答：', eoa='\n\n', **kwargs):
        super().__init__(**kwargs)
        self._user = user
        self._assistant = assistant
        self._eoh = eoh
        self._eoa = eoa

    def get_prompt(self, prompt):
        """Get prompt."""
        # need more check
        # https://github.com/THUDM/ChatGLM2-6B/issues/48
        # [64790, 64792] to be prepended
        ret = '[Round 1]\n\n'
        ret += f'{self._user}{prompt}{self._eoh}'
        ret += f'{self._assistant}'
        return ret

    def messages2prompt(self, messages, **kwargs):
        """Message to prompt."""
        if isinstance(messages, str):
            return self.get_prompt(messages)
        ret = ''
        count = 0
        for message in messages:
            role = message['role']
            content = get_text(message['content'])
            if role == 'user':
                count += 1
                ret += f'[Round {count}]\n\n'
                ret += f'{self._user}{content}{self._eoh}'
                ret += f'{self._assistant}'
            if role == 'assistant':
                ret += f'{content}'
        return ret

    @classmethod
    def match(cls, model_path: str, **kwargs) -> str | None:
        """Return the model_name that was registered to MODELS.

        Args:
            model_path (str): the model path used for matching.
        """
        path = model_path.lower()
        if 'chatglm2' in path:
            return 'chatglm'


@MODELS.register_module(name=['mistral', 'mixtral'])
class MistralChat(BaseChatTemplate):
    """Template of Mistral and Mixtral Instruct models.

    `https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.1`
    `https://huggingface.co/mistralai/Mixtral-8x7B-Instruct-v0.1`
    """

    def __init__(self, user='[INST] ', eoh=' [/INST]', eoa='</s>', **kwargs):
        super().__init__(user=user, eoh=eoh, eoa=eoa, **kwargs)

    @classmethod
    def match(cls, model_path: str, **kwargs) -> str | None:
        """Return the model_name that was registered to MODELS.

        Args:
            model_path (str): the model path used for matching.
        """
        model_path = model_path.lower()
        if 'instruct' in model_path or 'llava' in model_path:
            if 'mistral' in model_path:
                return 'mistral'
            if 'mixtral' in model_path:
                return 'mixtral'


@MODELS.register_module(name=['internvl-zh'])
class InternVLZH(BaseChatTemplate):

    def __init__(self, user='<human>: ', eoh=' ', assistant='<bot>: ', eoa='</s>', **kwargs):
        super().__init__(user=user, eoh=eoh, assistant=assistant, eoa=eoa, **kwargs)

    def get_prompt(self, prompt):
        if self.capability == 'chat':
            return super().get_prompt(prompt)[:-1]
        return super().get_prompt(prompt)

    def messages2prompt(self, messages, **kwargs):
        if isinstance(messages, str):
            return self.get_prompt(messages)
        prompt = super().messages2prompt(messages, **kwargs)
        if len(messages) and messages[-1]['role'] == 'assistant':
            return prompt
        return prompt[:-1]

    @classmethod
    def match(cls, model_path: str, **kwargs) -> str | None:
        """Return the model_name that was registered to MODELS.

        Args:
            model_path (str): the model path used for matching.
        """
        path = model_path.lower()
        if 'internvl-chat' in path and 'v1-1' in path:
            return 'internvl-zh'


@MODELS.register_module(name=['deepseek-vl'])
class DeepseekVL(BaseChatTemplate):

    def __init__(
            self,
            meta_instruction="""You are a helpful language and vision assistant. You are able to understand the visual content that the user provides, and assist the user with a variety of tasks using natural language.""",  # noqa: E501
            eosys='\n\n',
            user='User: ',
            eoh='\n\n',
            assistant='Assistant: ',
            eoa='<｜end▁of▁sentence｜>',
            **kwargs):
        super().__init__(meta_instruction=meta_instruction,
                         eosys=eosys,
                         user=user,
                         eoh=eoh,
                         assistant=assistant,
                         eoa=eoa,
                         **kwargs)

    def get_prompt(self, prompt):
        if self.capability == 'chat':
            return super().get_prompt(prompt)[:-1]
        return super().get_prompt(prompt)

    def messages2prompt(self, messages, **kwargs):
        if isinstance(messages, str):
            return self.get_prompt(messages)
        prompt = super().messages2prompt(messages, **kwargs)
        if len(messages) and messages[-1]['role'] == 'assistant':
            return prompt
        return prompt[:-1]

    @classmethod
    def match(cls, model_path: str, **kwargs) -> str | None:
        """Return the model_name that was registered to MODELS.

        Args:
            model_path (str): the model path used for matching.
        """
        path = model_path.lower()
        if 'deepseek-vl' in path and 'chat' in path:
            return 'deepseek-vl'


@MODELS.register_module(name=['deepseek-vl2'])
class DeepseekVL2(BaseChatTemplate):

    def __init__(self,
                 meta_instruction='',
                 eosys='',
                 user='<|User|>: ',
                 eoh='\n\n',
                 assistant='<|Assistant|>: ',
                 eoa='<｜end▁of▁sentence｜>',
                 **kwargs):
        super().__init__(meta_instruction=meta_instruction,
                         eosys=eosys,
                         user=user,
                         eoh=eoh,
                         assistant=assistant,
                         eoa=eoa,
                         **kwargs)

    def get_prompt(self, prompt):
        return super().get_prompt(prompt)[:-1]

    def messages2prompt(self, messages, **kwargs):
        if isinstance(messages, str):
            return self.get_prompt(messages)
        prompt = super().messages2prompt(messages, **kwargs)
        if len(messages) and messages[-1]['role'] == 'assistant':
            return prompt
        return prompt[:-1]

    @classmethod
    def match(cls, model_path: str, **kwargs) -> str | None:
        """Return the model_name that was registered to MODELS.

        Args:
            model_path (str): the model path used for matching.
        """
        path = model_path.lower()
        if 'deepseek-vl2' in path:
            return 'deepseek-vl2'


@MODELS.register_module(name=['deepseek-v4'])
class DeepseekV4ChatTemplate(BaseChatTemplate):
    """Chat template of DeepSeek-V4 models."""

    def __init__(self, eoa='<｜end▁of▁sentence｜>', stop_words=['<｜end▁of▁sentence｜>'], **kwargs):
        super().__init__(eoa=eoa, stop_words=stop_words, **kwargs)

    def get_prompt(self, prompt, sequence_start=True, **kwargs):
        messages = [{'role': 'user', 'content': prompt}]
        return self.messages2prompt(messages, sequence_start, **kwargs)

    def messages2prompt(self, messages, sequence_start=True, **kwargs):
        from lmdeploy.deepseek_recipe_adapter import render_prompt
        from lmdeploy.deepseek_v4_encoding import encode_messages

        if isinstance(messages, str):
            messages = [{'role': 'user', 'content': messages}]

        sequence_start = sequence_start and kwargs.pop('add_bos', True)
        prompt = render_prompt('dsv4', messages, sequence_start, kwargs)
        if prompt is not None:
            return prompt

        tools = self._normalize_tools(kwargs.pop('tools', None))
        messages = self._with_tools(messages, tools) if tools else list(messages)

        reasoning_effort = kwargs.pop('reasoning_effort', None)
        if reasoning_effort not in ('high', 'max'):
            reasoning_effort = None

        thinking = kwargs.pop('thinking', False)
        enable_thinking = kwargs.pop('enable_thinking', False)
        thinking = thinking or enable_thinking

        drop_thinking = kwargs.pop('drop_thinking', True)
        return encode_messages(messages,
                               thinking_mode='thinking' if thinking else 'chat',
                               drop_thinking=drop_thinking,
                               add_default_bos_token=sequence_start,
                               reasoning_effort=reasoning_effort)

    @staticmethod
    def tokenize_prompt(prompt, tokenizer, add_bos=True):
        from lmdeploy.deepseek_v41_encoding import _Prompt, tokenize_prompt

        if isinstance(prompt, _Prompt):
            return tokenize_prompt(prompt, tokenizer, add_bos=add_bos)
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        return ids[1:] if not add_bos and ids and ids[0] == tokenizer.bos_token_id else ids

    @staticmethod
    def _normalize_tools(tools):
        if not tools:
            return None

        normalized = []
        for tool in tools:
            if hasattr(tool, 'model_dump'):
                tool = tool.model_dump()
            if not isinstance(tool, dict):
                continue
            if 'function' in tool:
                normalized.append(tool)
            else:
                normalized.append({'type': 'function', 'function': tool})
        return normalized or None

    @staticmethod
    def _with_tools(messages, tools):
        messages = [dict(message) for message in messages]
        for message in messages:
            if message.get('role') in ('system', 'developer'):
                message['tools'] = tools
                return messages
        return [{'role': 'system', 'content': '', 'tools': tools}] + messages

    @classmethod
    def match(cls, model_path: str, trust_remote_code: bool = False, **kwargs) -> str | None:
        try:
            arch, cfg = get_model_arch(model_path, trust_remote_code=trust_remote_code)
            cfg_dict = cfg.to_dict()
        except Exception:
            cfg_dict = {}
            config_path = os.path.join(model_path, 'config.json')
            if os.path.exists(config_path):
                try:
                    with open(config_path, encoding='utf-8') as f:
                        cfg_dict = json.load(f)
                except Exception:
                    cfg_dict = {}
            arch = (cfg_dict.get('architectures') or [None])[0]

        if arch == 'DeepseekV4ForCausalLM' or cfg_dict.get('model_type') == 'deepseek_v4':
            return 'deepseek-v4'
        return None


@MODELS.register_module(name=['deepseek-v41'])
class DeepseekV41ChatTemplate(BaseChatTemplate):
    """Chat template of DeepSeek-V4.1 models."""

    preserves_content_parts = True

    def __init__(self, eoa='<｜end▁of▁sentence｜>', stop_words=None, **kwargs):
        if stop_words is None:
            stop_words = ['<｜end▁of▁sentence｜>']
        super().__init__(eoa=eoa, stop_words=stop_words, **kwargs)

    def get_prompt(self, prompt, sequence_start=True, **kwargs):
        messages = [{'role': 'user', 'content': prompt}]
        return self.messages2prompt(messages, sequence_start, **kwargs)

    @staticmethod
    def _strip_heavy_image_data(blocks):
        out = []
        changed = False
        for block in blocks:
            if not isinstance(block, dict):
                out.append(block)
                continue
            btype = block.get('type')
            if btype == 'image' and 'data' in block and block['data'] and not isinstance(block['data'], str):
                shallow = dict(block)
                shallow['data'] = '#image'
                out.append(shallow)
                changed = True
            elif btype == 'tool_result' and isinstance(block.get('content'), list):
                nested, nested_changed = DeepseekV41ChatTemplate._strip_heavy_image_data(block['content'])
                if nested_changed:
                    shallow = dict(block)
                    shallow['content'] = nested
                    out.append(shallow)
                    changed = True
                else:
                    out.append(block)
            else:
                out.append(block)
        return (out if changed else blocks), changed

    @classmethod
    def _prepare_messages_for_encoding(cls, messages, *, strip_image_data: bool):
        prepared = []
        for msg in messages:
            shallow = None
            if msg.get('role') == 'developer':
                shallow = dict(msg)
                shallow['role'] = 'system'
            if strip_image_data:
                cur = shallow if shallow is not None else msg
                if isinstance(cur.get('content'), list):
                    stripped, changed = cls._strip_heavy_image_data(cur['content'])
                    if changed:
                        shallow = dict(cur) if shallow is None else shallow
                        shallow['content'] = stripped
                if isinstance(cur.get('content_blocks'), list):
                    stripped, changed = cls._strip_heavy_image_data(cur['content_blocks'])
                    if changed:
                        shallow = dict(cur) if shallow is None else shallow
                        shallow['content_blocks'] = stripped
            prepared.append(shallow if shallow is not None else msg)
        return prepared

    def messages2prompt(self, messages, sequence_start=True, **kwargs):
        from lmdeploy.deepseek_recipe_adapter import generation_tail, render_prompt, resolve_effort, thinking_enabled
        from lmdeploy.deepseek_v41_encoding import REASONING_EFFORT_ALIASES, encode_messages

        if isinstance(messages, str):
            messages = [{'role': 'user', 'content': messages}]

        sequence_start = sequence_start and kwargs.pop('add_bos', True)
        prompt = render_prompt('dsv41', messages, sequence_start, kwargs)
        if prompt is not None:
            return prompt

        return_multi_modal_data = kwargs.pop('return_multi_modal_data', False)
        messages = self._prepare_messages_for_encoding(messages, strip_image_data=not return_multi_modal_data)

        tools = DeepseekV4ChatTemplate._normalize_tools(kwargs.pop('tools', None))
        if tools:
            messages = self._with_tools(messages, tools)

        context = kwargs.pop('context', None)
        tail_messages = list(context) + messages if context else messages
        task, continued = generation_tail(tail_messages, kwargs)
        # Respect explicit continuation settings on the Python path too.
        if (continued is not None and messages and continued is messages[-1]
                and 'wo_eos' not in messages[-1] and 'prefix' not in messages[-1]):
            messages[-1] = {**messages[-1], 'wo_eos': True}

        tier, budget = resolve_effort('dsv41', kwargs.pop('reasoning_effort', None))
        reasoning_effort = budget or REASONING_EFFORT_ALIASES.get(tier, tier)

        thinking_mode = 'thinking' if thinking_enabled(kwargs) else 'chat'
        kwargs.pop('thinking_mode', None)
        kwargs.pop('thinking', None)
        kwargs.pop('enable_thinking', None)
        kwargs.pop('task', None)

        drop_thinking = kwargs.pop('drop_thinking', True)
        return encode_messages(
            messages,
            thinking_mode=thinking_mode,
            context=context,
            drop_thinking=drop_thinking,
            add_default_bos_token=sequence_start,
            reasoning_effort=reasoning_effort,
            return_multi_modal_data=return_multi_modal_data,
            task=task,
        )

    @staticmethod
    def tokenize_prompt(prompt, tokenizer, add_bos=True):
        """Tokenize an intact prompt produced by :meth:`messages2prompt`
        preserving control-token spans."""
        from lmdeploy.deepseek_v41_encoding import tokenize_prompt

        return tokenize_prompt(prompt, tokenizer, add_bos=add_bos)

    @staticmethod
    def _with_tools(messages, tools):
        messages = [dict(message) for message in messages]
        # Attach top-level tools to the leading system message only (never a mid-conversation system message).
        if messages and messages[0].get('role') == 'system':
            if not messages[0].get('tools'):
                messages[0]['tools'] = tools
            return messages
        return [{'role': 'system', 'content': '', 'tools': tools}] + messages

    @classmethod
    def match(cls, model_path: str, trust_remote_code: bool = False, **kwargs) -> str | None:
        try:
            arch, cfg = get_model_arch(model_path, trust_remote_code=trust_remote_code)
            cfg_dict = cfg.to_dict()
        except Exception:
            cfg_dict = {}
            config_path = os.path.join(model_path, 'config.json')
            if os.path.exists(config_path):
                try:
                    with open(config_path, encoding='utf-8') as f:
                        cfg_dict = json.load(f)
                except Exception:
                    cfg_dict = {}
            arch = (cfg_dict.get('architectures') or [None])[0]

        if arch == 'DeepseekV41ForCausalLM' or cfg_dict.get('model_type') == 'deepseek_v41':
            return 'deepseek-v41'
        return None


@MODELS.register_module(name=['deepseek-v32', 'deepseek-v3.2'])
class DeepseekV32ChatTemplate(BaseChatTemplate):
    """Chat template of DeepSeek-V3.2 models."""

    def __init__(self, eoa='<｜end▁of▁sentence｜>', stop_words=['<｜end▁of▁sentence｜>'], **kwargs):
        super().__init__(eoa=eoa, stop_words=stop_words, **kwargs)

    def get_prompt(self, prompt, sequence_start=True, **kwargs):
        messages = [{'role': 'user', 'content': prompt}]
        return self.messages2prompt(messages, sequence_start, **kwargs)

    def messages2prompt(self, messages, sequence_start=True, **kwargs):
        from lmdeploy.deepseek_v32_encoding import encode_messages

        if isinstance(messages, str):
            messages = [{'role': 'user', 'content': messages}]

        tools = DeepseekV4ChatTemplate._normalize_tools(kwargs.pop('tools', None))
        messages = DeepseekV4ChatTemplate._with_tools(messages, tools) if tools else list(messages)

        thinking = kwargs.pop('thinking', False)
        enable_thinking = kwargs.pop('enable_thinking', False)
        thinking = thinking or enable_thinking

        drop_thinking = kwargs.pop('drop_thinking', None)
        if drop_thinking is None:
            drop_thinking = bool(messages and messages[-1].get('role') == 'user')

        return encode_messages(messages,
                               thinking_mode='thinking' if thinking else 'chat',
                               drop_thinking=drop_thinking,
                               add_default_bos_token=sequence_start)

    @classmethod
    def match(cls, model_path: str, trust_remote_code: bool = False, **kwargs) -> str | None:
        try:
            arch, cfg = get_model_arch(model_path, trust_remote_code=trust_remote_code)
            cfg_dict = cfg.to_dict()
        except Exception:
            cfg_dict = {}
            config_path = os.path.join(model_path, 'config.json')
            if os.path.exists(config_path):
                try:
                    with open(config_path, encoding='utf-8') as f:
                        cfg_dict = json.load(f)
                except Exception:
                    cfg_dict = {}
            arch = (cfg_dict.get('architectures') or [None])[0]

        if arch == 'DeepseekV32ForCausalLM' or cfg_dict.get('model_type') == 'deepseek_v32':
            return 'deepseek-v32'
        return None


@MODELS.register_module(name=['llava-chatml'])
class ChatmlDirect(BaseChatTemplate):

    def __init__(self,
                 system='<|im_start|>system\n',
                 meta_instruction='Answer the questions.',
                 eosys='<|im_end|>',
                 user='<|im_start|>user\n',
                 eoh='<|im_end|>',
                 assistant='<|im_start|>assistant\n',
                 eoa='<|im_end|>',
                 separator='',
                 **kwargs):
        super().__init__(system,
                         meta_instruction=meta_instruction,
                         eosys=eosys,
                         user=user,
                         eoh=eoh,
                         assistant=assistant,
                         eoa=eoa,
                         separator=separator,
                         **kwargs)

    @classmethod
    def match(cls, model_path: str, **kwargs) -> str | None:
        """Return the model_name that was registered to MODELS.

        Args:
            model_path (str): the model path used for matching.
        """
        path = model_path.lower()
        if 'llava' in path and 'v1.6-34b' in path:
            return 'llava-chatml'


@MODELS.register_module(name=['hf'])
class HFChatTemplate(BaseChatTemplate):
    """Chat template for HuggingFace models with `apply_chat_template` method.

    It MUST be at the end of @MODELS registry
    """

    uses_qwen4_encoder = False

    def __init__(self, model_path: str = '', trust_remote_code: bool = False, **kwargs):
        self.model_path = model_path
        try:
            from transformers import AutoProcessor, AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust_remote_code)

            # Some tokenizers do not have chat_template, in this case try to get chat_template from processor
            # If this still does not work, fallback to BaseChatTemplate.
            if getattr(self.tokenizer, 'chat_template', None) is None:
                try:
                    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=trust_remote_code)
                    self.tokenizer.chat_template = getattr(processor, 'chat_template', None)
                except Exception as e:
                    logger.warning(f'Failed to load processor from {model_path} for chat template. '
                                   f'Fallback to tokenizer only. Error: {e}')

            # Verify if the model can perform apply_chat_template with different roles.
            self.user_start, self.user_end, _, _ = self._user_instruction()
            self.assistant_start, self.assistant_end, _, _ = self._assistant_instruction()
            self.stop_words = []
            if hasattr(self.tokenizer, 'eos_token') and self.tokenizer.eos_token is not None:
                self.stop_words.append(self.tokenizer.eos_token)
            if hasattr(self.tokenizer, 'eot_token') and self.tokenizer.eot_token is not None:
                self.stop_words.append(self.tokenizer.eot_token)
            arch, _ = get_model_arch(model_path)
            self.uses_qwen4_encoder = arch in ('Qwen4MoeForConditionalGeneration', 'Qwen4MoeForCausalLM')
            self.is_gpt_oss = arch == 'GptOssForCausalLM'
            # GLM-5.3-Flash's multimodal architecture, not the text-only GLM-5.3.
            self.is_glm5_next = arch == 'Glm5NextForConditionalGeneration'
            if self.is_gpt_oss:
                self.stop_words.append('<|call|>')
        except Exception as e:
            raise ValueError(f'Try apply_chat_template failed: {e}')

    def encode_qwen4_messages(self, messages, **kwargs):
        """Keep data and protocol segments distinct in the Qwen4 tokenizer."""
        if isinstance(messages, str):
            messages = [dict(role='user', content=messages)]
        if not messages:
            raise ValueError('Qwen4 chat encoding requires at least one message.')
        continue_assistant = messages[-1]['role'] == 'assistant'
        if kwargs.get('chat_template') is not None:
            # The checkpoint's Python encoder ignores Jinja overrides. Dispatch
            # explicit templates to the Transformers Jinja implementation.
            from transformers import PreTrainedTokenizerBase
            return PreTrainedTokenizerBase.apply_chat_template(self.tokenizer,
                                                               messages,
                                                               tokenize=True,
                                                               return_dict=False,
                                                               continue_final_message=continue_assistant,
                                                               add_generation_prompt=not continue_assistant,
                                                               **kwargs)
        ids = self.tokenizer.apply_chat_template(messages,
                                                 tokenize=True,
                                                 add_generation_prompt=not continue_assistant,
                                                 **kwargs)
        if continue_assistant:
            # Qwen4 terminates each historical assistant turn with IM_END and a newline.
            suffix = self.tokenizer.encode('<|im_end|>\n', add_special_tokens=False)
            if not suffix or ids[-len(suffix):] != suffix:
                raise ValueError('Unexpected Qwen4 assistant turn terminator.')
            ids = ids[:-len(suffix)]
        return ids

    @staticmethod
    def reorder_qwen4_tool_messages(messages: list[dict]) -> list[dict]:
        """Match Qwen4ChatEncoder._reorder_tool_results without deep-copying
        media objects."""
        out: list[dict] = []
        id_index: dict[str, tuple[int, Any]] = {}
        i, n = 0, len(messages)
        while i < n:
            m = messages[i]
            role = m.get('role')
            if role == 'assistant':
                id_index = {}
                tool_calls = m.get('tool_calls')
                if isinstance(tool_calls, list):
                    for pos, tc in enumerate(tool_calls, start=1):
                        if not isinstance(tc, dict):
                            continue
                        cid = tc.get('id')
                        if cid is None:
                            continue
                        key = str(cid)
                        if key in id_index:
                            continue
                        fn = tc.get('function')
                        name = fn.get('name') if isinstance(fn, dict) else tc.get('name')
                        id_index[key] = (pos, name)
                out.append(m)
                i += 1
                continue
            if role != 'tool':
                out.append(m)
                i += 1
                continue
            run, off, unresolved = [], 0, False
            while i < n and messages[i].get('role') == 'tool':
                tm = messages[i]
                cid = tm.get('tool_call_id', tm.get('id'))
                matched = id_index.get(str(cid)) if cid is not None else None
                if matched is None:
                    unresolved = True
                    run.append((None, off, tm, None))
                else:
                    run.append((matched[0], off, tm, matched[1]))
                off += 1
                i += 1
            if unresolved:
                out.extend(t[2] for t in run)
            else:
                run.sort(key=lambda t: (t[0], t[1]))
                for _, _, tool_message, name in run:
                    resolved = dict(tool_message)
                    if name is not None:
                        resolved['tool'] = name
                        if 'name' in resolved:
                            resolved['name'] = name
                    out.append(resolved)
        return out

    def prepare_multimodal_messages(self, messages: list[dict]) -> list[dict]:
        """Match GLM-5.3-Flash and Qwen4 tool rendering order before collecting
        media.

        Both templates reorder an unambiguous, contiguous tool-result run to match the preceding assistant's tool-call
        order so prompt rendering and media collection agree. Other templates keep their original message order.
        """
        if self.uses_qwen4_encoder:
            return self.reorder_qwen4_tool_messages(messages)
        if not self.is_glm5_next:
            return messages
        ordered = list(messages)
        start = 0
        while start < len(ordered):
            if ordered[start]['role'] != 'tool':
                start += 1
                continue
            end = start + 1
            while end < len(ordered) and ordered[end]['role'] == 'tool':
                end += 1
            group = ordered[start:end]
            has_media = any(isinstance(message.get('content'), list)
                            and any(isinstance(part, dict) and part.get('type') in ('image', 'video', 'audio')
                                    for part in message['content']) for message in group)
            previous = ordered[start - 1] if start else {}
            calls = (previous.get('tool_calls') or []) if previous.get('role') == 'assistant' else []
            # Match the template's tool_call_id/id fallback. Ambiguous groups
            # are rendered in input order, so leave their media in that order.
            call_ids = [call.get('tool_call_id') or call.get('id') for call in calls]
            result_ids = [message.get('tool_call_id') or message.get('id') for message in group]
            valid_ids = all(isinstance(identifier, str) and identifier for identifier in call_ids + result_ids)
            if (has_media and call_ids and valid_ids
                    and len(set(call_ids)) == len(call_ids) and len(set(result_ids)) == len(result_ids)
                    and set(result_ids).issubset(call_ids)):
                positions = {identifier: index for index, identifier in enumerate(call_ids)}
                ordered[start:end] = sorted(group, key=lambda message: positions[message.get('tool_call_id')
                                                                                or message.get('id')])
            start = end
        return ordered

    def get_prompt(self, prompt, **kwargs):
        messages = [{'role': 'user', 'content': prompt}]
        return self.messages2prompt(messages, **kwargs)

    def messages2prompt(self, messages, **kwargs):
        if isinstance(messages, str):
            messages = [{'role': 'user', 'content': messages}]
        assert all(isinstance(m, dict) and 'role' in m and 'content' in m for m in messages), \
            'Each message should be a dict with "role" and "content" keys.'

        if 'enable_thinking' in kwargs and kwargs['enable_thinking'] is None:
            # Workaround for internlm/Intern-S1: when enable_thinking=None passed apply_chat_template,
            # the <think> tag is not generated.
            kwargs.pop('enable_thinking')
        if 'reasoning_effort' in kwargs and kwargs['reasoning_effort'] is None:
            kwargs.pop('reasoning_effort')
        if self.is_gpt_oss:
            gpt_oss_messages = []
            for message in messages:
                reasoning = message.get('reasoning_content')
                if message['role'] == 'assistant' and reasoning and 'thinking' not in message:
                    content = message.get('content') or ''
                    if message.get('tool_calls') and content:
                        # The GPT-OSS template uses one analysis slot for a tool-call turn.
                        reasoning, content = f'{reasoning}\n\n{content}', ''
                    message = {**message, 'content': content, 'thinking': reasoning}
                gpt_oss_messages.append(message)
            messages = gpt_oss_messages
        preserve_end = kwargs.pop('preserve_assistant_end', False)
        add_generation_prompt = messages[-1]['role'] != 'assistant'
        prompt = self.tokenizer.apply_chat_template(messages,
                                                    tokenize=False,
                                                    add_generation_prompt=add_generation_prompt,
                                                    **kwargs)
        if not preserve_end and messages[-1]['role'] == 'assistant' and self.assistant_end:
            prompt = prompt[:-len(self.assistant_end)]  # prefix of response to let the model complete the response
        if self.is_gpt_oss and not kwargs.get('tools'):
            # for gpt-oss model, remove this seems more conducive to instruction following.
            prompt = prompt.replace('commentary, ', '', 1)
        if (self.is_glm5_next and add_generation_prompt and kwargs.get('enable_thinking') is False
                and prompt.endswith('<think>')):
            # Early GLM-5.3 templates unconditionally open a thinking block.
            # Prefill its closing tag so disabled thinking starts at the answer.
            prompt += '</think>'
        return prompt

    def _user_instruction(self):
        """Extract user message template markers from the tokenizer's chat
        template."""

        messages = [{'role': 'user', 'content': 'sentinel'}]
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False)
        user_pos = prompt.find('sentinel')
        user_start = prompt[:user_pos]
        user_end = prompt[user_pos + len('sentinel'):]
        return user_start, user_end, messages, prompt

    def _assistant_instruction(self):
        """Extract assistant message template markers from the tokenizer's chat
        template."""

        # Some models, such as google/gemma-2-2b-it, require conversation roles to strictly
        # alternate between 'user' and 'assistant' (e.g., user/assistant/user/assistant...).
        # Consequently, we construct test messages containing both user and assistant roles
        # with special tokens, and parse the assistant tag according to user markers and
        # special tokens.
        messages = [{'role': 'user', 'content': 'placeholder'}, {'role': 'assistant', 'content': 'sentinel'}]
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False)
        user_end_pos = prompt.find(self.user_end)
        assistant_pos = prompt.find('sentinel')
        assistant_start = prompt[user_end_pos + len(self.user_end):assistant_pos]
        assistant_end = prompt[assistant_pos + len('sentinel'):]
        return assistant_start, assistant_end, messages, prompt

    def _system_instruction(self):
        """Extract system message template markers from the tokenizer's chat
        template."""
        messages = [{'role': 'system', 'content': 'sentinel'}]
        try:
            prompt = self.tokenizer.apply_chat_template(messages, tokenize=False)
            system_pos = prompt.find('sentinel')
            if system_pos == -1:
                return None, None, [], self.tokenizer.bos_token or ''
            system_start = prompt[:system_pos]
            system_end = prompt[system_pos + len('sentinel'):]
            return system_start, system_end, messages, prompt
        except Exception:
            # Some models, such as google/gemma-2-2b-it, do not support a system role in the message structure.
            return None, None, [], self.tokenizer.bos_token or ''

    @classmethod
    def match(cls, model_path: str, trust_remote_code: bool = False) -> str | None:
        try:
            cls(model_path, trust_remote_code=trust_remote_code)
        except Exception:
            return False
        return True


def get_chat_template(model_path: str, config: ChatTemplateConfig | None = None,
                      trust_remote_code: bool = False) -> BaseChatTemplate:
    """Get the chat template for the model.

    Args:
        model_path (str): the model path.
        config (ChatTemplateConfig | None): the chat template config.
        trust_remote_code (bool): whether to trust remote code.
    Returns:
        BaseChatTemplate: the chat template.
    """
    if config is not None:
        return config.chat_template(trust_remote_code=trust_remote_code)
    chat_template_name = 'base'
    for name, model in MODELS.module_dict.items():
        if model.match(model_path, trust_remote_code=trust_remote_code):
            chat_template_name = name
            break
    config = ChatTemplateConfig(chat_template_name, model_path=model_path)
    return config.chat_template(trust_remote_code=trust_remote_code)
