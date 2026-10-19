from soteria import Primitive, RecordType, SequenceType

ITEM = RecordType((("id", Primitive.STRING), ("text", Primitive.STRING)))
CONTEXT = RecordType((("items", SequenceType(ITEM)),))
TASK_ID = "audit.batch"
