"""Target-native tool projection checks, not a deployment schema validator.

Original tools are always sent unchanged to the native template. Omitted scalar
constraints are permitted only for the local unconstrained target sampling policy;
this does not certify provider strict-mode, argument validation, or tool execution.
"""
import math
import re

METADATA = {'title', 'default', 'example', 'examples', '$schema'}
CONSTRAINTS = {'minimum', 'maximum', 'exclusiveMinimum', 'exclusiveMaximum',
               'minLength', 'maxLength', 'minItems', 'maxItems', 'uniqueItems',
               'minProperties', 'maxProperties', 'pattern', 'format', 'additionalProperties'}
STRUCTURES = {'$ref', '$dynamicRef', '$defs', 'definitions', 'defs', 'anyOf',
              'oneOf', 'allOf', 'any_of', 'if', 'then', 'else', 'not', 'const',
              'dependentSchemas', 'patternProperties', 'prefixItems', 'contains'}
NATIVE = {'type', 'description', 'properties', 'required', 'nullable', 'enum', 'items'}
TYPES = {'string', 'integer', 'number', 'boolean', 'array', 'object', 'null'}


def valid_name(name):
    return isinstance(name, str) and bool(re.fullmatch(r'[\w.-]+', name))


def validate_tools(tools, fail, flags):
    def node(value, where='root'):
        if not isinstance(value, dict): fail('unsupported_tool_schema_structure')
        if set(value) & STRUCTURES: fail('unsupported_tool_schema_reference_or_composition')
        if set(value) - NATIVE - METADATA - CONSTRAINTS: fail('unsupported_tool_schema_extension')
        typ=value.get('type')
        if not isinstance(typ,str) or typ.lower() not in TYPES: fail('unsupported_tool_schema_type')
        typ=typ.lower()
        if where=='root' and typ!='object': fail('nonobject_tool_parameters')
        if 'description' in value and not isinstance(value['description'],str): fail('invalid_tool_schema_description')
        if 'properties' in value and (typ!='object' or not isinstance(value['properties'],dict)): fail('invalid_tool_schema_properties')
        if 'items' in value and (typ!='array' or not isinstance(value['items'],dict)): fail('unsupported_tool_schema_items')
        if 'required' in value and (typ!='object' or not isinstance(value['required'],list) or any(not isinstance(v,str) for v in value['required'])): fail('invalid_tool_schema_required')
        if 'nullable' in value and type(value['nullable']) is not bool: fail('invalid_tool_schema_nullable')
        if 'enum' in value and (not isinstance(value['enum'],list) or not value['enum']): fail('invalid_tool_schema_enum')
        if typ=='object' and where=='property' and 'properties' not in value and set(value)-{'description','type','required','nullable'}:
            fail('native_object_fallback_ambiguous')
        for k,v in value.items():
            if k=='additionalProperties' and type(v) is not bool: fail('unsupported_additional_properties_schema')
            if k in {'uniqueItems'} and type(v) is not bool: fail('invalid_tool_schema_constraint')
            if k in {'format','pattern'} and not isinstance(v,str): fail('invalid_tool_schema_constraint')
            if k in CONSTRAINTS-{'additionalProperties','uniqueItems','format','pattern'} and (type(v) not in (int,float) or not math.isfinite(v)): fail('invalid_tool_schema_constraint')
            # Array item descriptors are serialized key-by-key, unlike properties.
            consumed = where in ('items','generic') or k in ({'type','properties','required'} if where=='root' else NATIVE)
            if k=='enum' and where=='property' and typ!='string': consumed=False
            if not consumed:
                category='metadata' if k in METADATA or (where=='root' and k=='description') else 'constraint'
                flags.add('native_omits_'+category+':'+where+':'+k)
        for name,child in value.get('properties',{}).items():
            if not valid_name(name): fail('unsafe_tool_parameter_name')
            node(child,'generic' if where=='generic' else 'property')
        if value.get('items'): node(value['items'],'generic' if where in ('items','generic') else 'items')
    names=set()
    if not isinstance(tools,list): fail('invalid_tools')
    for tool in tools:
        if not isinstance(tool,dict) or set(tool)-{'type','function','strict'} or tool.get('type')!='function': fail('unsupported_tool_definition')
        f=tool.get('function')
        if not isinstance(f,dict) or set(f)-{'name','description','parameters','strict'}: fail('unsupported_tool_definition')
        if not valid_name(f.get('name')) or f['name'] in names: fail('invalid_or_duplicate_tool_name')
        names.add(f['name'])
        if 'description' in f and not isinstance(f['description'],str): fail('invalid_tool_description')
        for obj in (tool,f):
            if 'strict' in obj:
                if type(obj['strict']) is not bool: fail('invalid_tool_strict_setting')
                flags.add('native_omits_constraint:tool:strict')
        if f.get('parameters') not in (None, {}): node(f['parameters'])
    if any(f.startswith('native_omits_constraint') for f in flags):
        flags.add('target_policy:unconstrained_native_sampling')


def validate_arguments(value, fail):
    if isinstance(value,dict):
        for k,v in value.items():
            if not valid_name(k): fail('unsafe_tool_argument_name')
            validate_arguments(v,fail)
    elif isinstance(value,list):
        for v in value: validate_arguments(v,fail)
    elif isinstance(value,float):
        if not math.isfinite(value): fail('nonfinite_tool_argument')
    elif value is not None and type(value) not in (str,int,bool):
        fail('invalid_tool_argument_value')
