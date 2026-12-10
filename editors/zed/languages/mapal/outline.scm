(fn_declaration
  "fn" @context
  name: (identifier) @name
  (generic_params)? @context
  (parameter_list) @context) @item

(type_declaration
  "type" @context
  name: (identifier) @name
  (generic_params)? @context) @item

(type_declaration
  (field_declaration
    name: (identifier) @name) @item)
