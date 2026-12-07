{#- Class page: description, summary tables, then every member in full.
    Set ``own_only`` (torch_class.rst) to skip members inherited from other classes. -#}
{%- set stage_methods = ["_encoding_layer", "_variational_layer", "_measurement_layer", "_circuit"] -%}
{#- Methods in reading order: the encoder contract first, then the rest alphabetically. -#}
{%- set preferred = ["num_wires", "encode", "measure", "decode", "decode_batch", "weight_shapes", "forward"] -%}
{%- set candidates = [] -%}
{%- for item in methods if item != "__init__" and (not own_only or item not in inherited_members) -%}
{%- set _ = candidates.append(item) -%}
{%- endfor -%}
{%- set show = [] -%}
{%- for item in preferred if item in candidates -%}
{%- set _ = show.append(item) -%}
{%- endfor -%}
{%- for item in candidates if item not in preferred -%}
{%- set _ = show.append(item) -%}
{%- endfor -%}
{%- if own_only -%}
{%- for item in stage_methods if objname == "BaseQNN" and item in members -%}
{%- set _ = show.append(item) -%}
{%- endfor -%}
{%- endif -%}
{%- set callable = "__call__" in members and not own_only -%}
{%- set torch_attrs = ["training", "dump_patches", "call_super_init", "T_destination"] -%}
{%- set attrs = attributes | reject("in", ((inherited_members | list) + torch_attrs) if own_only else []) | list -%}
{{ objname | escape | underline }}

.. currentmodule:: {{ module }}

.. autoclass:: {{ objname }}
   :show-inheritance:
   :no-members:

{% if callable or show %}
.. rubric:: Methods

.. autosummary::
   :nosignatures:
{% if callable %}
   ~{{ objname }}.__call__
{%- endif %}
{%- for item in show %}
   ~{{ objname }}.{{ item }}
{%- endfor %}
{% endif %}

{% if attrs %}
.. rubric:: Attributes

.. autosummary::
   :nosignatures:
{% for item in attrs %}
   ~{{ objname }}.{{ item }}
{%- endfor %}
{% endif %}

{% if callable or show or attrs %}
.. rubric:: Details
{% endif %}
{% if callable %}
.. automethod:: {{ objname }}.__call__
{% endif %}
{%- for item in show %}
.. automethod:: {{ objname }}.{{ item }}
{% endfor %}
{%- for item in attrs %}
.. autoattribute:: {{ objname }}.{{ item }}
{% endfor %}
