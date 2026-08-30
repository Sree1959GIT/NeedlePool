from needlepool.budget import count_tokens
from needlepool.tools.mcp import narrow_schema

VERBOSE_MCP_TOOL = {
    "name": "search_documents",
    "description": (
        "Search across all indexed documents in the workspace using a combination of "
        "full-text and semantic search. This tool supports advanced filtering by "
        "author, date range, document type, and custom metadata fields. Results are "
        "returned in relevance order and include snippets with highlighted matches. "
        "Use this tool whenever the user asks to find, look up, locate or retrieve "
        "any document, file, note, or record from the workspace."
    ),
    "inputSchema": {
        "type": "object",
        "$defs": {
            "DateRange": {
                "type": "object",
                "properties": {"start": {"type": "string", "format": "date"},
                               "end": {"type": "string", "format": "date"}},
            },
        },
        "properties": {
            "query": {"type": "string", "minLength": 1, "maxLength": 200,
                      "description": "The search query, in natural language, describing "
                                     "what the user is looking for in as much detail as "
                                     "possible for the best relevance ranking."},
            "author": {"anyOf": [{"type": "string"}, {"type": "null"}],
                       "description": "Filter to a single author."},
            "doc_type": {"type": "string",
                         "enum": ["note", "email", "pdf", "spreadsheet"]},
            "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 10},
            "range": {"$ref": "#/$defs/DateRange"},
            "metadata": {"type": "object", "additionalProperties": {"type": "string"}},
            "verbose": {"type": "boolean"},
            "cursor": {"type": "string"},
            "include_drafts": {"type": "boolean"},
            "highlight": {"type": "boolean"},
        },
        "required": ["query"],
    },
}


def test_narrowing_fits_the_window():
    result = narrow_schema(VERBOSE_MCP_TOOL, max_tokens=90)
    assert result.tokens <= 90
    assert count_tokens(str(result.schema)) < count_tokens(str(VERBOSE_MCP_TOOL))


def test_narrowing_keeps_the_constraints_the_grammar_can_enforce():
    """Enums, patterns and bounds are free accuracy -- they must survive."""
    props = narrow_schema(VERBOSE_MCP_TOOL, max_tokens=200).schema["parameters"]["properties"]
    assert props["doc_type"]["enum"] == ["note", "email", "pdf", "spreadsheet"]
    assert props["limit"]["maximum"] == 100
    assert props["query"]["maxLength"] == 200


def test_required_field_survives_even_the_tightest_budget():
    result = narrow_schema(VERBOSE_MCP_TOOL, max_tokens=40)
    props = result.schema["parameters"]["properties"]
    assert list(props) == ["query"], "required fields are never dropped"
    assert result.lossy


def test_required_fields_survive_the_property_budget():
    result = narrow_schema(VERBOSE_MCP_TOOL, max_properties=3)
    assert "query" in result.schema["parameters"]["properties"]
    assert result.schema["parameters"]["required"] == ["query"]


def test_optional_union_collapses_to_the_real_type():
    props = narrow_schema(VERBOSE_MCP_TOOL).schema["parameters"]["properties"]
    assert props["author"]["type"] == "string"


def test_ref_is_resolved_not_left_dangling():
    props = narrow_schema(VERBOSE_MCP_TOOL, max_properties=8).schema["parameters"]["properties"]
    if "range" in props:
        assert "$ref" not in str(props["range"])


def test_losses_are_reported_not_silent():
    result = narrow_schema(VERBOSE_MCP_TOOL, max_properties=4)
    assert result.lossy
    assert any("over property budget" in d for d in result.dropped)
