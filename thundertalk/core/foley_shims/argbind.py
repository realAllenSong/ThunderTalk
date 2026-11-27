"""Import-time stand-in for ``argbind`` (see README.md). Only decorators run."""


def bind(*args, **kwargs):
    if len(args) == 1 and callable(args[0]) and not kwargs:
        return args[0]
    return lambda fn: fn


def parse_args(*_args, **_kwargs):
    raise RuntimeError("argbind is not available in ThunderTalk's foley worker")


def scope(*_args, **_kwargs):
    raise RuntimeError("argbind is not available in ThunderTalk's foley worker")
