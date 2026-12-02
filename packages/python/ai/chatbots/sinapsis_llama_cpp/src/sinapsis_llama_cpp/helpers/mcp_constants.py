class MCPConstants:
    """Constants for MCP tool integration."""

    TOOL_CALL_START = "TOOL_CALL"
    TOOL_CALL_END = "END_TOOL_CALL"

    TOOL_CALL_FAILED_PREFIX = "TOOL CALL FAILED: "
    TOOL_RESULT_PREFIX = "Tool result for "
    FAILED_SUFFIX = ": FAILED - "

    DEFAULT_SYSTEM_PROMPT = (
        "You are a helpful AI assistant with access to tools. When you need to get "
        "real-time information or perform actions, you MUST use the available tools. "
        "Always use tools when the user asks for current information, weather, "
        "searches, or any data you cannot provide from your training."
    )

    TOOL_USAGE_GUIDELINES = """

# Tool Usage Guidelines

## CRITICAL: Always follow the DISCOVER → ACT pattern and use the EXACT tool call format.

## MANDATORY Tool Call Format (EXACT):
TOOL_CALL
tool_name: exact_tool_name_here
args: {"param1": "value1", "param2": "value2"}
END_TOOL_CALL

## DISCOVER → ACT Pattern:
1. ALWAYS use discovery tools FIRST (tools with: list, get, read, search, info, describe)
2. THEN use action tools with discovered information (tools with: create, write, apply, delete)
3. NEVER guess paths, directories, or parameters

## Best Practices:
1. Read error messages carefully
2. Use discovery tools to understand the problem
3. Try different approaches based on findings
4. Never retry the exact same failed call
5. When working with files, always check available paths first
6. Use absolute paths when possible
7. Include appropriate file extensions when creating files

## Error Handling Flow:
1. Tool fails → Read the error message
2. Use discovery tools to understand the environment
3. Adjust parameters based on discoveries
4. Retry with corrected information"""
