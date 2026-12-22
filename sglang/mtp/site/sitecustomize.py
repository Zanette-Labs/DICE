# Loaded by every Python process of a run that has this directory first on PYTHONPATH.  DICE_MTP=1 installs DICE for
# SGLang's native EAGLE / MTP worker (../dice_mtp.py, loaded by path as dice_mtp); unset: SGLang is untouched.
import os as _os

_D = _os.path.dirname(_os.path.abspath(__file__))
if _os.environ.get("DICE_MTP") == "1":
    import importlib.util as _u
    import sys as _sys
    _spec = _u.spec_from_file_location("dice_mtp", _os.path.join(_D, "..", "dice_mtp.py"))
    _m = _u.module_from_spec(_spec)
    _sys.modules["dice_mtp"] = _m
    _spec.loader.exec_module(_m)
    _m.install()
