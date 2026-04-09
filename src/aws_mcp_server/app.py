"""
AWS Chat Application - FastAPI backend with MCP integration
"""
import asyncio
import json
import os
import uuid
from datetime import datetime
from typing import Optional, List, Dict, Any
from contextlib import asynccontextmanager

# Load environment variables from .env file
from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

# Import MCP client
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

# LLM imports - support multiple providers
try:
    from openai import AsyncOpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

try:
    from anthropic import AsyncAnthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False

# Store conversation history
conversations: Dict[str, List[Dict[str, Any]]] = {}

# MCP tools cache
mcp_tools: List[Dict[str, Any]] = []

# MCP Session
mcp_session: Optional[ClientSession] = None


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str
    conversation_id: Optional[str] = None
    model: str = "gpt-4"  # or "claude-3-sonnet"
    stream: bool = False


class ChatResponse(BaseModel):
    response: str
    conversation_id: str
    tools_used: List[str] = []


async def get_mcp_tools():
    """Get available tools from MCP server."""
    global mcp_tools
    
    if mcp_tools:
        return mcp_tools
    
    try:
        # Pass environment variables to MCP server subprocess
        env = os.environ.copy()
        
        server_params = StdioServerParameters(
            command="uv",
            args=["run", "aws-mcp-server"],
            cwd=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            env=env
        )
        
        async with stdio_client(server_params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools_response = await session.list_tools()
                mcp_tools = [
                    {
                        "type": "function",
                        "function": {
                            "name": tool.name,
                            "description": tool.description,
                            "parameters": tool.inputSchema
                        }
                    }
                    for tool in tools_response.tools
                ]
                return mcp_tools
    except Exception as e:
        print(f"Error getting MCP tools: {e}")
        return []


async def call_mcp_tool(tool_name: str, arguments: dict) -> str:
    """Call a tool on the MCP server."""
    try:
        # Pass environment variables to MCP server subprocess
        env = os.environ.copy()
        
        server_params = StdioServerParameters(
            command="uv",
            args=["run", "aws-mcp-server"],
            cwd=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            env=env
        )
        
        async with stdio_client(server_params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(tool_name, arguments)
                if result.content:
                    return result.content[0].text
                return json.dumps({"error": "No result from tool"})
    except Exception as e:
        return json.dumps({"error": str(e)})


async def chat_with_openai(messages: List[dict], tools: List[dict], stream: bool = False):
    """Chat using OpenAI API."""
    if not OPENAI_AVAILABLE:
        raise HTTPException(status_code=500, detail="OpenAI library not installed")
    
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="OPENAI_API_KEY not set")
    
    client = AsyncOpenAI(api_key=api_key)
    
    # System message for AWS assistant
    system_message = {
        "role": "system",
        "content": """You are an AWS Cloud Expert Assistant. You help users manage and query their AWS infrastructure.

You have access to various AWS tools that can:
- List and manage EC2 instances, VPCs, security groups, subnets
- List and manage S3 buckets and objects
- List and manage Lambda functions
- List and manage RDS databases
- List and manage DynamoDB tables
- List IAM users, roles, and policies
- Get CloudWatch metrics, alarms, and logs
- List and manage ECS clusters and services
- List and manage EKS clusters
- List SNS topics and SQS queues
- Get cost and usage data
- And much more!

When a user asks about their AWS resources, use the appropriate tools to fetch the information.
Always provide clear, formatted responses with relevant details.
If an operation fails, explain what went wrong and suggest solutions.
Format large data outputs in a readable way using tables or bullet points."""
    }
    
    all_messages = [system_message] + messages
    tools_used = []
    
    while True:
        response = await client.chat.completions.create(
            model="gpt-4o",
            messages=all_messages,
            tools=tools if tools else None,
            tool_choice="auto" if tools else None,
        )
        
        assistant_message = response.choices[0].message
        
        # Check if the model wants to use tools
        if assistant_message.tool_calls:
            all_messages.append({
                "role": "assistant",
                "content": assistant_message.content,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments
                        }
                    }
                    for tc in assistant_message.tool_calls
                ]
            })
            
            # Execute each tool call
            for tool_call in assistant_message.tool_calls:
                tool_name = tool_call.function.name
                try:
                    arguments = json.loads(tool_call.function.arguments)
                except:
                    arguments = {}
                
                tools_used.append(tool_name)
                tool_result = await call_mcp_tool(tool_name, arguments)
                
                all_messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": tool_result
                })
        else:
            # No more tool calls, return the response
            return assistant_message.content or "", tools_used


async def chat_with_anthropic(messages: List[dict], tools: List[dict], stream: bool = False):
    """Chat using Anthropic Claude API."""
    if not ANTHROPIC_AVAILABLE:
        raise HTTPException(status_code=500, detail="Anthropic library not installed")
    
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="ANTHROPIC_API_KEY not set")
    
    client = AsyncAnthropic(api_key=api_key)
    
    # Convert tools to Anthropic format
    anthropic_tools = [
        {
            "name": tool["function"]["name"],
            "description": tool["function"]["description"],
            "input_schema": tool["function"]["parameters"]
        }
        for tool in tools
    ] if tools else []
    
    # System message for AWS assistant
    system = """You are an AWS Cloud Expert Assistant. You help users manage and query their AWS infrastructure.

You have access to various AWS tools that can:
- List and manage EC2 instances, VPCs, security groups, subnets
- List and manage S3 buckets and objects
- List and manage Lambda functions
- List and manage RDS databases
- List and manage DynamoDB tables
- List IAM users, roles, and policies
- Get CloudWatch metrics, alarms, and logs
- List and manage ECS clusters and services
- List and manage EKS clusters
- List SNS topics and SQS queues
- Get cost and usage data
- And much more!

When a user asks about their AWS resources, use the appropriate tools to fetch the information.
Always provide clear, formatted responses with relevant details.
If an operation fails, explain what went wrong and suggest solutions.
Format large data outputs in a readable way using tables or bullet points."""
    
    # Convert messages to Anthropic format
    anthropic_messages = []
    for msg in messages:
        if msg["role"] == "user":
            anthropic_messages.append({"role": "user", "content": msg["content"]})
        elif msg["role"] == "assistant":
            anthropic_messages.append({"role": "assistant", "content": msg["content"]})
    
    tools_used = []
    
    while True:
        response = await client.messages.create(
            model="claude-3-sonnet-20240229",
            max_tokens=4096,
            system=system,
            messages=anthropic_messages,
            tools=anthropic_tools if anthropic_tools else None,
        )
        
        # Check for tool use
        tool_use_blocks = [block for block in response.content if block.type == "tool_use"]
        
        if tool_use_blocks:
            # Add assistant's response with tool use
            anthropic_messages.append({
                "role": "assistant",
                "content": response.content
            })
            
            # Execute tools and add results
            tool_results = []
            for tool_use in tool_use_blocks:
                tool_name = tool_use.name
                arguments = tool_use.input
                tools_used.append(tool_name)
                
                tool_result = await call_mcp_tool(tool_name, arguments)
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": tool_use.id,
                    "content": tool_result
                })
            
            anthropic_messages.append({
                "role": "user",
                "content": tool_results
            })
        else:
            # Extract text response
            text_content = ""
            for block in response.content:
                if hasattr(block, "text"):
                    text_content += block.text
            return text_content, tools_used


# FastAPI app
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Load MCP tools
    print("Loading MCP tools...")
    await get_mcp_tools()
    print(f"Loaded {len(mcp_tools)} tools")
    yield
    # Shutdown
    print("Shutting down...")


app = FastAPI(
    title="AWS Chat Application",
    description="ChatGPT-like interface for AWS management",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the chat UI."""
    return get_chat_html()


@app.get("/api/tools")
async def list_tools():
    """List available AWS tools."""
    tools = await get_mcp_tools()
    return {"tools": tools, "count": len(tools)}


@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Process a chat message."""
    # Get or create conversation
    conversation_id = request.conversation_id or str(uuid.uuid4())
    if conversation_id not in conversations:
        conversations[conversation_id] = []
    
    # Add user message to history
    conversations[conversation_id].append({
        "role": "user",
        "content": request.message
    })
    
    # Get MCP tools
    tools = await get_mcp_tools()
    
    # Choose LLM provider
    try:
        if "claude" in request.model.lower():
            response_text, tools_used = await chat_with_anthropic(
                conversations[conversation_id],
                tools,
                request.stream
            )
        else:
            response_text, tools_used = await chat_with_openai(
                conversations[conversation_id],
                tools,
                request.stream
            )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
    # Add assistant response to history
    conversations[conversation_id].append({
        "role": "assistant",
        "content": response_text
    })
    
    return ChatResponse(
        response=response_text,
        conversation_id=conversation_id,
        tools_used=tools_used
    )


@app.get("/api/conversations/{conversation_id}")
async def get_conversation(conversation_id: str):
    """Get conversation history."""
    if conversation_id not in conversations:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return {"messages": conversations[conversation_id]}


@app.delete("/api/conversations/{conversation_id}")
async def delete_conversation(conversation_id: str):
    """Delete a conversation."""
    if conversation_id in conversations:
        del conversations[conversation_id]
    return {"status": "deleted"}


@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "tools_loaded": len(mcp_tools)
    }


def get_chat_html():
    """Return the chat UI HTML."""
    return """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AWS Chat - Cloud Management Assistant</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/styles/github-dark.min.css">
    <script src="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/highlight.min.js"></script>
    <script src="https://cdnjs.cloudflare.com/ajax/libs/marked/11.1.1/marked.min.js"></script>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        :root {
            --bg-primary: #0f0f0f;
            --bg-secondary: #1a1a1a;
            --bg-tertiary: #2a2a2a;
            --text-primary: #ffffff;
            --text-secondary: #a0a0a0;
            --accent: #ff9900;
            --accent-hover: #ffad33;
            --border: #333333;
            --success: #10b981;
            --error: #ef4444;
            --aws-orange: #ff9900;
        }
        
        body {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            background: var(--bg-primary);
            color: var(--text-primary);
            height: 100vh;
            display: flex;
            overflow: hidden;
        }
        
        /* Sidebar */
        .sidebar {
            width: 260px;
            background: var(--bg-secondary);
            border-right: 1px solid var(--border);
            display: flex;
            flex-direction: column;
            height: 100vh;
        }
        
        .sidebar-header {
            padding: 16px;
            border-bottom: 1px solid var(--border);
        }
        
        .logo {
            display: flex;
            align-items: center;
            gap: 12px;
            margin-bottom: 16px;
        }
        
        .logo-icon {
            width: 40px;
            height: 40px;
            background: linear-gradient(135deg, var(--aws-orange), #ec7211);
            border-radius: 10px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: 700;
            font-size: 18px;
        }
        
        .logo-text {
            font-size: 20px;
            font-weight: 700;
        }
        
        .logo-text span {
            color: var(--aws-orange);
        }
        
        .new-chat-btn {
            width: 100%;
            padding: 12px 16px;
            background: var(--bg-tertiary);
            border: 1px solid var(--border);
            border-radius: 8px;
            color: var(--text-primary);
            font-size: 14px;
            font-weight: 500;
            cursor: pointer;
            display: flex;
            align-items: center;
            gap: 8px;
            transition: all 0.2s;
        }
        
        .new-chat-btn:hover {
            background: var(--border);
        }
        
        .conversations {
            flex: 1;
            overflow-y: auto;
            padding: 8px;
        }
        
        .conversation-item {
            padding: 12px;
            border-radius: 8px;
            cursor: pointer;
            margin-bottom: 4px;
            display: flex;
            align-items: center;
            gap: 12px;
            transition: background 0.2s;
        }
        
        .conversation-item:hover {
            background: var(--bg-tertiary);
        }
        
        .conversation-item.active {
            background: var(--bg-tertiary);
        }
        
        .conversation-icon {
            font-size: 16px;
        }
        
        .conversation-title {
            font-size: 14px;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        
        .sidebar-footer {
            padding: 16px;
            border-top: 1px solid var(--border);
        }
        
        .model-selector {
            width: 100%;
            padding: 10px 12px;
            background: var(--bg-tertiary);
            border: 1px solid var(--border);
            border-radius: 8px;
            color: var(--text-primary);
            font-size: 14px;
            cursor: pointer;
        }
        
        /* Main Chat Area */
        .main {
            flex: 1;
            display: flex;
            flex-direction: column;
            height: 100vh;
        }
        
        .chat-header {
            padding: 16px 24px;
            border-bottom: 1px solid var(--border);
            display: flex;
            align-items: center;
            justify-content: space-between;
        }
        
        .chat-title {
            font-size: 18px;
            font-weight: 600;
        }
        
        .status-badge {
            display: flex;
            align-items: center;
            gap: 8px;
            padding: 6px 12px;
            background: var(--bg-tertiary);
            border-radius: 20px;
            font-size: 13px;
        }
        
        .status-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: var(--success);
        }
        
        .messages-container {
            flex: 1;
            overflow-y: auto;
            padding: 24px;
        }
        
        .message {
            max-width: 800px;
            margin: 0 auto 24px;
            display: flex;
            gap: 16px;
        }
        
        .message-avatar {
            width: 36px;
            height: 36px;
            border-radius: 8px;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
            font-size: 14px;
            font-weight: 600;
        }
        
        .user-avatar {
            background: linear-gradient(135deg, #6366f1, #8b5cf6);
        }
        
        .assistant-avatar {
            background: linear-gradient(135deg, var(--aws-orange), #ec7211);
        }
        
        .message-content {
            flex: 1;
            line-height: 1.7;
        }
        
        .message-role {
            font-weight: 600;
            margin-bottom: 8px;
            font-size: 14px;
        }
        
        .message-text {
            color: var(--text-secondary);
        }
        
        .message-text p {
            margin-bottom: 12px;
        }
        
        .message-text pre {
            background: var(--bg-secondary);
            border: 1px solid var(--border);
            border-radius: 8px;
            padding: 16px;
            overflow-x: auto;
            margin: 12px 0;
        }
        
        .message-text code {
            font-family: 'Menlo', 'Monaco', monospace;
            font-size: 13px;
        }
        
        .message-text ul, .message-text ol {
            margin: 12px 0;
            padding-left: 24px;
        }
        
        .message-text li {
            margin-bottom: 6px;
        }
        
        .message-text table {
            width: 100%;
            border-collapse: collapse;
            margin: 12px 0;
        }
        
        .message-text th, .message-text td {
            padding: 10px 12px;
            border: 1px solid var(--border);
            text-align: left;
        }
        
        .message-text th {
            background: var(--bg-tertiary);
            font-weight: 600;
        }
        
        .tools-used {
            margin-top: 12px;
            padding: 12px;
            background: var(--bg-secondary);
            border-radius: 8px;
            font-size: 13px;
        }
        
        .tools-label {
            color: var(--aws-orange);
            font-weight: 500;
            margin-bottom: 6px;
        }
        
        .tool-tag {
            display: inline-block;
            padding: 4px 8px;
            background: var(--bg-tertiary);
            border-radius: 4px;
            margin: 2px 4px 2px 0;
            font-family: monospace;
            font-size: 12px;
        }
        
        /* Input Area */
        .input-container {
            padding: 24px;
            border-top: 1px solid var(--border);
        }
        
        .input-wrapper {
            max-width: 800px;
            margin: 0 auto;
            position: relative;
        }
        
        .chat-input {
            width: 100%;
            padding: 16px 60px 16px 20px;
            background: var(--bg-secondary);
            border: 1px solid var(--border);
            border-radius: 12px;
            color: var(--text-primary);
            font-size: 15px;
            font-family: inherit;
            resize: none;
            min-height: 56px;
            max-height: 200px;
            outline: none;
            transition: border-color 0.2s;
        }
        
        .chat-input:focus {
            border-color: var(--aws-orange);
        }
        
        .chat-input::placeholder {
            color: var(--text-secondary);
        }
        
        .send-btn {
            position: absolute;
            right: 12px;
            bottom: 12px;
            width: 36px;
            height: 36px;
            background: var(--aws-orange);
            border: none;
            border-radius: 8px;
            color: var(--bg-primary);
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: center;
            transition: all 0.2s;
        }
        
        .send-btn:hover {
            background: var(--accent-hover);
        }
        
        .send-btn:disabled {
            background: var(--bg-tertiary);
            cursor: not-allowed;
        }
        
        .input-hint {
            text-align: center;
            margin-top: 12px;
            font-size: 12px;
            color: var(--text-secondary);
        }
        
        /* Welcome Screen */
        .welcome {
            flex: 1;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            padding: 24px;
        }
        
        .welcome-icon {
            width: 80px;
            height: 80px;
            background: linear-gradient(135deg, var(--aws-orange), #ec7211);
            border-radius: 20px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 32px;
            margin-bottom: 24px;
        }
        
        .welcome-title {
            font-size: 28px;
            font-weight: 700;
            margin-bottom: 12px;
        }
        
        .welcome-subtitle {
            color: var(--text-secondary);
            font-size: 16px;
            margin-bottom: 32px;
            text-align: center;
            max-width: 500px;
        }
        
        .suggestions {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 12px;
            max-width: 700px;
        }
        
        .suggestion {
            padding: 16px;
            background: var(--bg-secondary);
            border: 1px solid var(--border);
            border-radius: 12px;
            cursor: pointer;
            transition: all 0.2s;
        }
        
        .suggestion:hover {
            border-color: var(--aws-orange);
            background: var(--bg-tertiary);
        }
        
        .suggestion-icon {
            font-size: 20px;
            margin-bottom: 8px;
        }
        
        .suggestion-text {
            font-size: 14px;
            color: var(--text-secondary);
        }
        
        /* Loading */
        .typing-indicator {
            display: flex;
            gap: 6px;
            padding: 12px 16px;
        }
        
        .typing-dot {
            width: 8px;
            height: 8px;
            background: var(--aws-orange);
            border-radius: 50%;
            animation: typing 1.4s infinite ease-in-out;
        }
        
        .typing-dot:nth-child(2) { animation-delay: 0.2s; }
        .typing-dot:nth-child(3) { animation-delay: 0.4s; }
        
        @keyframes typing {
            0%, 60%, 100% { transform: translateY(0); }
            30% { transform: translateY(-8px); }
        }
        
        /* Scrollbar */
        ::-webkit-scrollbar {
            width: 8px;
        }
        
        ::-webkit-scrollbar-track {
            background: transparent;
        }
        
        ::-webkit-scrollbar-thumb {
            background: var(--border);
            border-radius: 4px;
        }
        
        ::-webkit-scrollbar-thumb:hover {
            background: var(--text-secondary);
        }
        
        /* Responsive */
        @media (max-width: 768px) {
            .sidebar {
                position: absolute;
                left: -260px;
                z-index: 100;
                transition: left 0.3s;
            }
            
            .sidebar.open {
                left: 0;
            }
            
            .suggestions {
                grid-template-columns: 1fr;
            }
        }
    </style>
</head>
<body>
    <aside class="sidebar">
        <div class="sidebar-header">
            <div class="logo">
                <div class="logo-icon">☁️</div>
                <div class="logo-text">AWS <span>Chat</span></div>
            </div>
            <button class="new-chat-btn" onclick="newChat()">
                <span>+</span> New Chat
            </button>
        </div>
        <div class="conversations" id="conversations">
            <!-- Conversations will be listed here -->
        </div>
        <div class="sidebar-footer">
            <select class="model-selector" id="modelSelector">
                <option value="gpt-4">GPT-4 Turbo</option>
                <option value="claude-3-sonnet">Claude 3 Sonnet</option>
            </select>
        </div>
    </aside>
    
    <main class="main">
        <header class="chat-header">
            <h1 class="chat-title">AWS Cloud Assistant</h1>
            <div class="status-badge">
                <div class="status-dot"></div>
                <span id="toolsCount">Loading tools...</span>
            </div>
        </header>
        
        <div class="messages-container" id="messages">
            <div class="welcome" id="welcome">
                <div class="welcome-icon">☁️</div>
                <h2 class="welcome-title">AWS Cloud Assistant</h2>
                <p class="welcome-subtitle">
                    I can help you manage your AWS infrastructure. Ask me about EC2 instances, 
                    S3 buckets, Lambda functions, costs, and more!
                </p>
                <div class="suggestions">
                    <div class="suggestion" onclick="sendSuggestion('List all my EC2 instances')">
                        <div class="suggestion-icon">💻</div>
                        <div class="suggestion-text">List all my EC2 instances</div>
                    </div>
                    <div class="suggestion" onclick="sendSuggestion('Show my S3 buckets')">
                        <div class="suggestion-icon">🪣</div>
                        <div class="suggestion-text">Show my S3 buckets</div>
                    </div>
                    <div class="suggestion" onclick="sendSuggestion('What are my AWS costs this month?')">
                        <div class="suggestion-icon">💰</div>
                        <div class="suggestion-text">What are my AWS costs this month?</div>
                    </div>
                    <div class="suggestion" onclick="sendSuggestion('List my Lambda functions')">
                        <div class="suggestion-icon">⚡</div>
                        <div class="suggestion-text">List my Lambda functions</div>
                    </div>
                </div>
            </div>
        </div>
        
        <div class="input-container">
            <div class="input-wrapper">
                <textarea 
                    class="chat-input" 
                    id="chatInput" 
                    placeholder="Ask about your AWS resources..."
                    rows="1"
                    onkeydown="handleKeyDown(event)"
                ></textarea>
                <button class="send-btn" id="sendBtn" onclick="sendMessage()">
                    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                        <path d="M22 2L11 13M22 2L15 22L11 13M11 13L2 9L22 2"/>
                    </svg>
                </button>
            </div>
            <div class="input-hint">
                Press Enter to send, Shift+Enter for new line
            </div>
        </div>
    </main>

    <script>
        let conversationId = null;
        let conversationHistory = [];
        let isLoading = false;
        
        // Configure marked
        marked.setOptions({
            highlight: function(code, lang) {
                if (lang && hljs.getLanguage(lang)) {
                    return hljs.highlight(code, { language: lang }).value;
                }
                return hljs.highlightAuto(code).value;
            },
            breaks: true
        });
        
        // Load tools count on page load
        async function loadToolsCount() {
            try {
                const response = await fetch('/api/tools');
                const data = await response.json();
                document.getElementById('toolsCount').textContent = `${data.count} AWS tools ready`;
            } catch (error) {
                document.getElementById('toolsCount').textContent = 'Tools unavailable';
            }
        }
        
        // Auto-resize textarea
        const chatInput = document.getElementById('chatInput');
        chatInput.addEventListener('input', function() {
            this.style.height = 'auto';
            this.style.height = Math.min(this.scrollHeight, 200) + 'px';
        });
        
        function handleKeyDown(event) {
            if (event.key === 'Enter' && !event.shiftKey) {
                event.preventDefault();
                sendMessage();
            }
        }
        
        function newChat() {
            conversationId = null;
            conversationHistory = [];
            document.getElementById('messages').innerHTML = `
                <div class="welcome" id="welcome">
                    <div class="welcome-icon">☁️</div>
                    <h2 class="welcome-title">AWS Cloud Assistant</h2>
                    <p class="welcome-subtitle">
                        I can help you manage your AWS infrastructure. Ask me about EC2 instances, 
                        S3 buckets, Lambda functions, costs, and more!
                    </p>
                    <div class="suggestions">
                        <div class="suggestion" onclick="sendSuggestion('List all my EC2 instances')">
                            <div class="suggestion-icon">💻</div>
                            <div class="suggestion-text">List all my EC2 instances</div>
                        </div>
                        <div class="suggestion" onclick="sendSuggestion('Show my S3 buckets')">
                            <div class="suggestion-icon">🪣</div>
                            <div class="suggestion-text">Show my S3 buckets</div>
                        </div>
                        <div class="suggestion" onclick="sendSuggestion('What are my AWS costs this month?')">
                            <div class="suggestion-icon">💰</div>
                            <div class="suggestion-text">What are my AWS costs this month?</div>
                        </div>
                        <div class="suggestion" onclick="sendSuggestion('List my Lambda functions')">
                            <div class="suggestion-icon">⚡</div>
                            <div class="suggestion-text">List my Lambda functions</div>
                        </div>
                    </div>
                </div>
            `;
        }
        
        function sendSuggestion(text) {
            document.getElementById('chatInput').value = text;
            sendMessage();
        }
        
        async function sendMessage() {
            const input = document.getElementById('chatInput');
            const message = input.value.trim();
            
            if (!message || isLoading) return;
            
            isLoading = true;
            document.getElementById('sendBtn').disabled = true;
            
            // Remove welcome screen
            const welcome = document.getElementById('welcome');
            if (welcome) welcome.remove();
            
            // Add user message
            addMessage('user', message);
            input.value = '';
            input.style.height = 'auto';
            
            // Show typing indicator
            showTypingIndicator();
            
            try {
                const model = document.getElementById('modelSelector').value;
                const response = await fetch('/api/chat', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        message: message,
                        conversation_id: conversationId,
                        model: model
                    })
                });
                
                const data = await response.json();
                
                if (!response.ok) {
                    throw new Error(data.detail || 'Failed to get response');
                }
                
                conversationId = data.conversation_id;
                removeTypingIndicator();
                addMessage('assistant', data.response, data.tools_used);
                
            } catch (error) {
                removeTypingIndicator();
                addMessage('assistant', `Error: ${error.message}. Make sure your API keys are configured.`);
            }
            
            isLoading = false;
            document.getElementById('sendBtn').disabled = false;
        }
        
        function addMessage(role, content, toolsUsed = []) {
            const messagesContainer = document.getElementById('messages');
            const messageDiv = document.createElement('div');
            messageDiv.className = 'message';
            
            const avatarClass = role === 'user' ? 'user-avatar' : 'assistant-avatar';
            const avatarText = role === 'user' ? '👤' : '☁️';
            const roleName = role === 'user' ? 'You' : 'AWS Assistant';
            
            let toolsHtml = '';
            if (toolsUsed && toolsUsed.length > 0) {
                toolsHtml = `
                    <div class="tools-used">
                        <div class="tools-label">🔧 Tools used:</div>
                        ${toolsUsed.map(t => `<span class="tool-tag">${t}</span>`).join('')}
                    </div>
                `;
            }
            
            messageDiv.innerHTML = `
                <div class="message-avatar ${avatarClass}">${avatarText}</div>
                <div class="message-content">
                    <div class="message-role">${roleName}</div>
                    <div class="message-text">${marked.parse(content)}</div>
                    ${toolsHtml}
                </div>
            `;
            
            messagesContainer.appendChild(messageDiv);
            messagesContainer.scrollTop = messagesContainer.scrollHeight;
            
            // Apply syntax highlighting to code blocks
            messageDiv.querySelectorAll('pre code').forEach((block) => {
                hljs.highlightElement(block);
            });
        }
        
        function showTypingIndicator() {
            const messagesContainer = document.getElementById('messages');
            const typingDiv = document.createElement('div');
            typingDiv.className = 'message';
            typingDiv.id = 'typing-indicator';
            typingDiv.innerHTML = `
                <div class="message-avatar assistant-avatar">☁️</div>
                <div class="message-content">
                    <div class="message-role">AWS Assistant</div>
                    <div class="typing-indicator">
                        <div class="typing-dot"></div>
                        <div class="typing-dot"></div>
                        <div class="typing-dot"></div>
                    </div>
                </div>
            `;
            messagesContainer.appendChild(typingDiv);
            messagesContainer.scrollTop = messagesContainer.scrollHeight;
        }
        
        function removeTypingIndicator() {
            const indicator = document.getElementById('typing-indicator');
            if (indicator) indicator.remove();
        }
        
        // Initialize
        loadToolsCount();
    </script>
</body>
</html>
"""


def main():
    """Run the chat application."""
    import argparse
    parser = argparse.ArgumentParser(description="AWS Chat Application")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind to")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind to")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload")
    args = parser.parse_args()
    
    print(f"""
    ╔══════════════════════════════════════════════════════════╗
    ║           AWS Chat Application Starting...               ║
    ╠══════════════════════════════════════════════════════════╣
    ║  Open http://localhost:{args.port} in your browser          ║
    ║                                                          ║
    ║  Make sure to set environment variables:                 ║
    ║  - OPENAI_API_KEY (for GPT-4)                           ║
    ║  - ANTHROPIC_API_KEY (for Claude)                       ║
    ║  - AWS_ACCESS_KEY_ID                                    ║
    ║  - AWS_SECRET_ACCESS_KEY                                ║
    ║  - AWS_DEFAULT_REGION (optional)                        ║
    ╚══════════════════════════════════════════════════════════╝
    """)
    
    uvicorn.run(
        "aws_mcp_server.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload
    )


if __name__ == "__main__":
    main()
