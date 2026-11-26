"""Declarative pickle inspection ONLY: never imports/calls serialized globals.

GLOBAL/REDUCE/NEWOBJ/BUILD become inert records. No pickle.load, eval, tensor
rebuilding or allowlisting. Unsupported opcodes fail closed. Metadata is not
proof of tensor values, training provenance, or historical forward semantics.
"""

import math
import pickletools


class Record:
    def __init__(self, kind, target=None, args=None, offset=None):
        self.kind, self.target, self.args, self.offset = kind, target, args, offset
        self.state = None


def parse(data):
    stack, memo, mark = [], {}, object()

    def marked():
        i = len(stack) - 1
        while i >= 0 and stack[i] is not mark:
            i -= 1
        if i < 0:
            raise ValueError("Missing MARK")
        items = stack[i + 1 :]
        del stack[i:]
        return items

    for op, arg, pos in pickletools.genops(data):
        n = op.name
        if n == "PROTO":
            if arg != 2:
                raise ValueError(f"Unsupported protocol {arg}")
        elif n == "MARK":
            stack.append(mark)
        elif n in {"BINUNICODE", "BININT", "BININT1", "BININT2", "BINFLOAT", "LONG1", "LONG4"}:
            stack.append(arg)
        elif n in {"NONE", "NEWTRUE", "NEWFALSE"}:
            stack.append({"NONE": None, "NEWTRUE": True, "NEWFALSE": False}[n])
        elif n in {"EMPTY_DICT", "EMPTY_LIST", "EMPTY_TUPLE"}:
            stack.append({"EMPTY_DICT": dict, "EMPTY_LIST": list, "EMPTY_TUPLE": tuple}[n]())
        elif n in {"BINPUT", "LONG_BINPUT"}:
            memo[arg] = stack[-1]
        elif n in {"BINGET", "LONG_BINGET"}:
            stack.append(memo[arg])
        elif n == "GLOBAL":
            stack.append(Record("global", arg, offset=pos))
        elif n in {"REDUCE", "NEWOBJ"}:
            args, target = stack.pop(), stack.pop()
            # The empty OrderedDict constructor is modeled as a plain dictionary.
            # This is an explicit syntax interpretation; the callable is never used.
            if (
                n == "REDUCE"
                and isinstance(target, Record)
                and target.target == "collections OrderedDict"
                and args == ()
            ):
                stack.append({})
            else:
                stack.append(Record(n, target, args, pos))
        elif n == "BINPERSID":
            stack.append(Record("storage", args=stack.pop(), offset=pos))
        elif n == "BUILD":
            state = stack.pop()
            if not isinstance(stack[-1], Record):
                raise ValueError("BUILD target is not inert record")
            stack[-1].state = state
        elif n == "TUPLE":
            stack.append(tuple(marked()))
        elif n in {"TUPLE1", "TUPLE2", "TUPLE3"}:
            count = int(n[-1])
            value = tuple(stack[-count:])
            del stack[-count:]
            stack.append(value)
        elif n == "APPEND":
            value = stack.pop()
            stack[-1].append(value)
        elif n == "APPENDS":
            value = marked()
            stack[-1].extend(value)
        elif n == "SETITEM":
            value, key = stack.pop(), stack.pop()
            stack[-1][key] = value
        elif n == "SETITEMS":
            values = marked()
            if len(values) % 2:
                raise ValueError("Odd dictionary pair sequence")
            for key, value in zip(values[::2], values[1::2]):
                stack[-1][key] = value
        elif n == "STOP":
            if len(stack) != 1 or pos != len(data) - 1:
                raise ValueError("Invalid final stack")
            return stack[0]
        else:
            raise ValueError(f"Unsupported opcode {n} at {pos}")
    raise ValueError("Missing STOP")


def typename(obj):
    return obj.target.target if isinstance(obj, Record) and isinstance(obj.target, Record) else None


def primitive(value, depth=0):
    if depth > 20:
        return "<depth limit>"
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (list, tuple)):
        return [primitive(x, depth + 1) for x in value]
    if isinstance(value, dict):
        return {str(k): primitive(v, depth + 1) for k, v in value.items()}
    return {"inert_type": typename(value), "offset": getattr(value, "offset", None)}


def tensor_metadata(value):
    parameter = typename(value) == "torch._utils _rebuild_parameter"
    requires_grad = value.args[1] if parameter else None
    if parameter:
        value = value.args[0]
    if typename(value) != "torch._utils _rebuild_tensor_v2":
        raise ValueError(f"Unsupported tensor expression {typename(value)}")
    storage, offset, shape, stride = value.args[:4]
    if not isinstance(storage, Record) or storage.kind != "storage":
        raise ValueError("Unsupported storage")
    tag, dtype, key, location, size = storage.args
    if tag != "storage" or not isinstance(dtype, Record):
        raise ValueError("Invalid storage metadata")
    return {
        "shape": list(shape),
        "stride": list(stride),
        "numel": math.prod(shape),
        "storage_type": dtype.target,
        "storage_key": key,
        "storage_numel": size,
        "storage_offset": offset,
        "location": location,
        "parameter": parameter,
        "requires_grad": requires_grad,
        "pickle_offset": value.offset,
    }


def inventory(root):
    modules, tensors = {}, {}
    active = set()

    def visit(obj, name):
        if not isinstance(obj, Record) or not isinstance(obj.state, dict):
            raise TypeError(f"Invalid module at {name}")
        if id(obj) in active:
            raise ValueError("Module cycle")
        active.add(id(obj))
        state = obj.state
        nonpersistent = state.get("_non_persistent_buffers_set")
        if isinstance(nonpersistent, Record) and typename(nonpersistent) == "__builtin__ set":
            nonpersistent = nonpersistent.args[0] if nonpersistent.args else []
        elif nonpersistent is None:
            nonpersistent = []
        else:
            raise ValueError("Unsupported nonpersistent buffer declaration")
        attrs = {
            k: primitive(v) for k, v in state.items() if not k.startswith("_") and k not in {"yaml", "args", "names"}
        }
        modules[name] = {"type": typename(obj), "pickle_offset": obj.offset, "attributes": attrs}
        for group in ("_parameters", "_buffers"):
            for k, value in state.get(group, {}).items():
                if value is not None:
                    key = f"{name}.{k}" if name else k
                    tensors[key] = {
                        **tensor_metadata(value),
                        "kind": group,
                        "persistent": group == "_parameters" or k not in nonpersistent,
                    }
        for k, child in state.get("_modules", {}).items():
            if child is not None:
                visit(child, f"{name}.{k}" if name else k)
        active.remove(id(obj))

    visit(root, "")
    return {
        "modules": modules,
        "tensors": tensors,
        "parameter_numel": sum(v["numel"] for v in tensors.values() if v["kind"] == "_parameters"),
        "buffer_numel": sum(v["numel"] for v in tensors.values() if v["kind"] == "_buffers"),
        "yaml": primitive(root.state.get("yaml")),
        "names": primitive(root.state.get("names")),
        "args": primitive(root.state.get("args")),
    }
