from soteria import Effects, Primitive, RecordType, ToolDefinition

PATH = RecordType((("path", Primitive.STRING),))
WRITE_ARGS = RecordType((("path", Primitive.STRING), ("text", Primitive.STRING)))
WRITE = ToolDefinition("files.write", WRITE_ARGS, Primitive.UNIT, effects=Effects((), ("files",)))
READ = ToolDefinition("files.read", PATH, Primitive.STRING, effects=Effects(("files",), ()))


class FileTools:
    namespace, version, types = "files.tools", "1", ()
    tools = (READ, WRITE)
