"""Device switch shared by every program that uses gtlib (run once, from gtlib/__init__.py, the first time any gtlib module is imported).

  RT_CPU=1 (the CPU switch; give it together with CUDA_VISIBLE_DEVICES=-1): CUDA_VISIBLE_DEVICES is set to '99', torch is imported and must not
           see a GPU (fails closed).  gtlib/s3/s3r4_model.py additionally sets its DEV to 'cpu' when it is loaded.
  otherwise: the GPU index is CUDA_VISIBLE_DEVICES when it is set (an entry's --gpu N sets it before this point), else 0.
torch does not initialise CUDA on import, so this takes effect as long as no program touches CUDA before importing gtlib."""
import os

STATE = {}


def device_env():
    if STATE: return STATE['device']
    if os.environ.get('RT_CPU') == '1':
        os.environ['CUDA_VISIBLE_DEVICES'] = '99'
        import torch
        assert not torch.cuda.is_available(), 'RT_CPU=1 but CUDA is visible'
        STATE['device'] = 'cpu'
    else:
        os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
        STATE['device'] = 'cuda'
    return STATE['device']
