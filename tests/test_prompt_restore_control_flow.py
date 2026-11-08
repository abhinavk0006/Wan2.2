"""Exercise actual prompt-preparation control flow without model weights or Torch."""
import ast
import gc
import logging
from pathlib import Path
import time
from types import SimpleNamespace
import unittest

class RestorePromptTests(unittest.TestCase):
    def test_released_encoder_reference_is_refreshed(self):
        source=Path(__file__).resolve().parents[1]/'quantization/kaggle_generate_video.py'
        tree=ast.parse(source.read_text(encoding='utf-8'))
        worker=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='WanVideoWorker')
        method=next(n for n in worker.body if isinstance(n,ast.FunctionDef) and n.name=='prepare_prompts')
        module=ast.Module(body=[method],type_ignores=[])
        namespace={'torch':SimpleNamespace(device=lambda x:x),'gc':gc,'time':time,'logging':logging}
        exec(compile(ast.fix_missing_locations(module),str(source),'exec'),namespace)
        calls=[]
        class Tensor:
            def detach(self): return self
            def cpu(self): return self
            def numel(self): return 1
            def element_size(self): return 4
        class Encoder:
            def __init__(self,active): self.model=object() if active else None
            def __call__(self,texts,device):
                if self.model is None: raise RuntimeError('stale released encoder')
                calls.extend(texts)
                return [Tensor()]
        class Cache:
            def key(self,*args): return str(args)
            def load(self,key): return None
            def save(self,*args): pass
        obj=SimpleNamespace(args=SimpleNamespace(lightning=True),model=SimpleNamespace(text_encoder=Encoder(False),sample_neg_prompt='negative'),
            _prompt_text_cache={},_prompt_context_cache={},_prompt_disk_cache=Cache())
        obj._restore_t5_after_expert_swap=lambda:setattr(obj.model,'text_encoder',Encoder(True))
        namespace['prepare_prompts'](obj,[{'cache_key':'new','prompt':'a new procedure'}])
        self.assertEqual(calls,['a new procedure'])
        self.assertIsNone(obj.model.text_encoder.model)
        self.assertTrue(obj._t5_released_for_expert_swap)
