"""
AWS Chat Application - FastAPI backend with MCP integration
"""
import asyncio
import json
import os
import uuid
import secrets
from datetime import datetime
from typing import Optional, List, Dict, Any
from contextlib import asynccontextmanager

# Load environment variables from .env file
from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, HTTPException, Request, Depends
from fastapi.responses import HTMLResponse, StreamingResponse, RedirectResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.sessions import SessionMiddleware
from pydantic import BaseModel
import uvicorn
import httpx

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

try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False

# Google OAuth configuration
GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID")
GOOGLE_CLIENT_SECRET = os.getenv("GOOGLE_CLIENT_SECRET")
GOOGLE_REDIRECT_URI = os.getenv("GOOGLE_REDIRECT_URI", "http://localhost:8080/auth/callback")

# Store user sessions
user_sessions: Dict[str, Dict[str, Any]] = {}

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
    model: str = "gemini-2.5-flash"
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


async def chat_with_gemini(messages: List[dict], tools: List[dict], stream: bool = False):
    """Chat using Google Gemini API."""
    if not GEMINI_AVAILABLE:
        raise HTTPException(status_code=500, detail="Google Generative AI library not installed. Run: pip install google-generativeai")
    
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY not set")
    
    genai.configure(api_key=api_key)
    
    # Build tool descriptions for the system prompt
    tool_descriptions = []
    for tool in tools:
        func = tool["function"]
        params = func.get("parameters", {}).get("properties", {})
        param_str = ", ".join([f"{k}: {v.get('type', 'any')}" for k, v in params.items()])
        tool_descriptions.append(f"- {func['name']}({param_str}): {func['description']}")
    
    tools_text = "\n".join(tool_descriptions[:30])  # Limit to first 30 tools
    
    system_instruction = f"""You are an AWS Cloud Expert Assistant. You help users manage and query their AWS infrastructure.

You have access to AWS tools. When a user asks about their AWS resources, you should call the appropriate tool.

To call a tool, respond with a JSON block in this exact format:
```tool_call
{{"tool": "tool_name", "arguments": {{"param1": "value1"}}}}
```

Available tools (showing first 30):
{tools_text}

After receiving tool results, provide a clear, formatted response with relevant details.
If an operation fails, explain what went wrong and suggest solutions.
Format large data outputs in a readable way using markdown tables or bullet points."""

    # Create the model
    model = genai.GenerativeModel(
        model_name="gemini-2.5-flash",
        system_instruction=system_instruction
    )
    
    # Convert messages to Gemini format
    gemini_history = []
    for msg in messages[:-1]:  # All messages except the last one
        if msg["role"] == "user":
            gemini_history.append({"role": "user", "parts": [msg["content"]]})
        elif msg["role"] == "assistant":
            gemini_history.append({"role": "model", "parts": [msg["content"]]})
    
    # Start chat with history
    chat = model.start_chat(history=gemini_history)
    
    # Get the last user message
    last_message = messages[-1]["content"] if messages else ""
    
    tools_used = []
    max_iterations = 5  # Prevent infinite loops
    
    import re
    
    for _ in range(max_iterations):
        # Send message
        try:
            response = await asyncio.to_thread(chat.send_message, last_message)
        except Exception as e:
            error_message = str(e)
            normalized_error = error_message.upper()

            if "API_KEY_INVALID" in normalized_error or "API KEY EXPIRED" in normalized_error:
                raise HTTPException(
                    status_code=401,
                    detail="Gemini API key is invalid or expired. Update GEMINI_API_KEY in .env, then restart the app or recreate the Docker container."
                ) from e

            raise HTTPException(
                status_code=500,
                detail=f"Gemini request failed: {error_message}"
            ) from e

        response_text = response.text
        
        # Check if the response contains a tool call
        tool_call_match = re.search(r'```tool_call\s*\n?({.*?})\s*\n?```', response_text, re.DOTALL)
        
        if tool_call_match:
            try:
                tool_call = json.loads(tool_call_match.group(1))
                tool_name = tool_call.get("tool")
                arguments = tool_call.get("arguments", {})
                
                if tool_name:
                    tools_used.append(tool_name)
                    tool_result = await call_mcp_tool(tool_name, arguments)
                    
                    # Send tool result back to continue the conversation
                    last_message = f"Tool '{tool_name}' returned:\n```\n{tool_result}\n```\n\nPlease provide a helpful response based on this data."
                    continue
            except json.JSONDecodeError:
                pass
        
        # No tool call found or tool call failed, return the response
        # Clean up any tool call blocks from the response
        clean_response = re.sub(r'```tool_call\s*\n?{.*?}\s*\n?```', '', response_text, flags=re.DOTALL).strip()
        return clean_response if clean_response else response_text, tools_used
    
    return "I encountered an issue processing your request. Please try again.", tools_used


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

# Session middleware for OAuth
app.add_middleware(
    SessionMiddleware,
    secret_key=os.getenv("SESSION_SECRET", secrets.token_hex(32))
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================
# Authentication Helper Functions
# ============================================

def get_current_user(request: Request) -> Optional[Dict[str, Any]]:
    """Get current logged-in user from session."""
    session_id = request.cookies.get("session_id")
    if session_id and session_id in user_sessions:
        return user_sessions[session_id]
    return None


def require_auth(request: Request) -> Dict[str, Any]:
    """Require authentication for route."""
    user = get_current_user(request)
    if not user:
        raise HTTPException(status_code=401, detail="Not authenticated")
    return user


# ============================================
# Authentication Routes
# ============================================

@app.get("/auth/login")
async def login(request: Request):
    """Redirect to Google OAuth."""
    if not GOOGLE_CLIENT_ID:
        raise HTTPException(status_code=500, detail="Google OAuth not configured. Set GOOGLE_CLIENT_ID in .env")
    
    # Generate state for CSRF protection
    state = secrets.token_urlsafe(32)
    request.session["oauth_state"] = state
    
    # Build Google OAuth URL
    params = {
        "client_id": GOOGLE_CLIENT_ID,
        "redirect_uri": GOOGLE_REDIRECT_URI,
        "response_type": "code",
        "scope": "openid email profile",
        "state": state,
        "access_type": "offline",
        "prompt": "consent"
    }
    
    auth_url = "https://accounts.google.com/o/oauth2/v2/auth?" + "&".join(f"{k}={v}" for k, v in params.items())
    return RedirectResponse(url=auth_url)


@app.get("/auth/callback")
async def auth_callback(request: Request, code: str = None, state: str = None, error: str = None):
    """Handle Google OAuth callback."""
    if error:
        return RedirectResponse(url=f"/login?error={error}")
    
    # Verify state
    stored_state = request.session.get("oauth_state")
    if not stored_state or stored_state != state:
        return RedirectResponse(url="/login?error=invalid_state")
    
    # Exchange code for tokens
    async with httpx.AsyncClient() as client:
        token_response = await client.post(
            "https://oauth2.googleapis.com/token",
            data={
                "client_id": GOOGLE_CLIENT_ID,
                "client_secret": GOOGLE_CLIENT_SECRET,
                "code": code,
                "grant_type": "authorization_code",
                "redirect_uri": GOOGLE_REDIRECT_URI
            }
        )
        
        if token_response.status_code != 200:
            return RedirectResponse(url="/login?error=token_exchange_failed")
        
        tokens = token_response.json()
        
        # Get user info
        userinfo_response = await client.get(
            "https://www.googleapis.com/oauth2/v2/userinfo",
            headers={"Authorization": f"Bearer {tokens['access_token']}"}
        )
        
        if userinfo_response.status_code != 200:
            return RedirectResponse(url="/login?error=userinfo_failed")
        
        user_info = userinfo_response.json()
    
    # Create session
    session_id = secrets.token_urlsafe(32)
    user_sessions[session_id] = {
        "id": user_info.get("id"),
        "email": user_info.get("email"),
        "name": user_info.get("name"),
        "picture": user_info.get("picture"),
        "logged_in_at": datetime.utcnow().isoformat()
    }
    
    # Set cookie and redirect to chat
    response = RedirectResponse(url="/")
    response.set_cookie(
        key="session_id",
        value=session_id,
        httponly=True,
        max_age=86400 * 7,  # 7 days
        samesite="lax"
    )
    return response


@app.get("/auth/logout")
async def logout(request: Request):
    """Logout user."""
    session_id = request.cookies.get("session_id")
    if session_id and session_id in user_sessions:
        del user_sessions[session_id]
    
    response = RedirectResponse(url="/login")
    response.delete_cookie("session_id")
    return response


@app.get("/api/user")
async def get_user(request: Request):
    """Get current user info."""
    user = get_current_user(request)
    if not user:
        return JSONResponse(status_code=401, content={"authenticated": False})
    return {"authenticated": True, "user": user}


@app.get("/login", response_class=HTMLResponse)
async def login_page(request: Request, error: str = None):
    """Serve the login page."""
    return get_login_html(error)


@app.get("/", response_class=HTMLResponse)
async def root(request: Request):
    """Serve the chat UI or redirect to login."""
    user = get_current_user(request)
    if not user:
        return RedirectResponse(url="/login")
    return get_chat_html(user)


@app.get("/api/tools")
async def list_tools(request: Request):
    """List available AWS tools."""
    user = get_current_user(request)
    if not user:
        raise HTTPException(status_code=401, detail="Not authenticated")
    tools = await get_mcp_tools()
    return {"tools": tools, "count": len(tools)}


@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: Request, chat_request: ChatRequest):
    """Process a chat message."""
    user = get_current_user(request)
    if not user:
        raise HTTPException(status_code=401, detail="Not authenticated")
    
    # Get or create conversation
    conversation_id = chat_request.conversation_id or str(uuid.uuid4())
    if conversation_id not in conversations:
        conversations[conversation_id] = []
    
    # Add user message to history
    conversations[conversation_id].append({
        "role": "user",
        "content": chat_request.message
    })
    
    # Get MCP tools
    tools = await get_mcp_tools()
    
    # Choose LLM provider
    try:
        if "claude" in chat_request.model.lower():
            response_text, tools_used = await chat_with_anthropic(
                conversations[conversation_id],
                tools,
                chat_request.stream
            )
        elif "gemini" in chat_request.model.lower():
            response_text, tools_used = await chat_with_gemini(
                conversations[conversation_id],
                tools,
                chat_request.stream
            )
        else:
            response_text, tools_used = await chat_with_gemini(
                conversations[conversation_id],
                tools,
                chat_request.stream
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


def get_login_html(error: str = None):
    """Return the login page HTML."""
    error_html = ""
    if error:
        error_messages = {
            "invalid_state": "Security validation failed. Please try again.",
            "token_exchange_failed": "Failed to authenticate with Google. Please try again.",
            "userinfo_failed": "Failed to get user information. Please try again."
        }
        error_html = f'<div class="error-message"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>{error_messages.get(error, error)}</div>'
    
    return f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Login - AWS Chat</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap" rel="stylesheet">
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}
        
        :root {{
            --bg-primary: #030712;
            --bg-secondary: #111827;
            --bg-tertiary: #1f2937;
            --bg-card: rgba(17, 24, 39, 0.8);
            --text-primary: #f9fafb;
            --text-secondary: #9ca3af;
            --text-muted: #6b7280;
            --aws-orange: #ff9900;
            --aws-orange-light: #ffb84d;
            --aws-orange-dark: #cc7a00;
            --border: rgba(255, 255, 255, 0.1);
            --border-hover: rgba(255, 153, 0, 0.3);
            --error: #ef4444;
            --success: #10b981;
            --glow: rgba(255, 153, 0, 0.15);
        }}
        
        body {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            background: var(--bg-primary);
            color: var(--text-primary);
            min-height: 100vh;
            display: flex;
            align-items: center;
            justify-content: center;
            overflow: hidden;
            position: relative;
        }}
        
        /* Animated background */
        .bg-gradient {{
            position: fixed;
            inset: 0;
            background: 
                radial-gradient(ellipse 80% 50% at 50% -20%, rgba(255, 153, 0, 0.15), transparent),
                radial-gradient(ellipse 60% 40% at 100% 100%, rgba(255, 153, 0, 0.1), transparent),
                radial-gradient(ellipse 40% 60% at 0% 100%, rgba(59, 130, 246, 0.08), transparent);
            pointer-events: none;
        }}
        
        .floating-shapes {{
            position: fixed;
            inset: 0;
            overflow: hidden;
            pointer-events: none;
        }}
        
        .shape {{
            position: absolute;
            border-radius: 50%;
            background: linear-gradient(135deg, rgba(255, 153, 0, 0.1), rgba(255, 153, 0, 0.02));
            animation: float 20s infinite ease-in-out;
        }}
        
        .shape:nth-child(1) {{
            width: 400px;
            height: 400px;
            top: -100px;
            right: -100px;
            animation-delay: 0s;
        }}
        
        .shape:nth-child(2) {{
            width: 300px;
            height: 300px;
            bottom: -50px;
            left: -50px;
            animation-delay: -5s;
        }}
        
        .shape:nth-child(3) {{
            width: 200px;
            height: 200px;
            top: 50%;
            left: 20%;
            animation-delay: -10s;
        }}
        
        @keyframes float {{
            0%, 100% {{ transform: translate(0, 0) rotate(0deg); }}
            25% {{ transform: translate(20px, -20px) rotate(5deg); }}
            50% {{ transform: translate(-10px, 20px) rotate(-5deg); }}
            75% {{ transform: translate(-20px, -10px) rotate(3deg); }}
        }}
        
        .login-container {{
            position: relative;
            z-index: 10;
            background: var(--bg-card);
            backdrop-filter: blur(20px);
            -webkit-backdrop-filter: blur(20px);
            border: 1px solid var(--border);
            border-radius: 24px;
            padding: 48px;
            max-width: 440px;
            width: 90%;
            text-align: center;
            box-shadow: 
                0 25px 50px -12px rgba(0, 0, 0, 0.5),
                0 0 0 1px rgba(255, 255, 255, 0.05) inset;
            animation: slideUp 0.6s ease-out;
        }}
        
        @keyframes slideUp {{
            from {{
                opacity: 0;
                transform: translateY(30px);
            }}
            to {{
                opacity: 1;
                transform: translateY(0);
            }}
        }}
        
        .logo-container {{
            position: relative;
            width: 88px;
            height: 88px;
            margin: 0 auto 28px;
        }}
        
        .logo {{
            width: 88px;
            height: 88px;
            background: linear-gradient(135deg, var(--aws-orange), var(--aws-orange-dark));
            border-radius: 22px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 42px;
            box-shadow: 
                0 10px 40px rgba(255, 153, 0, 0.3),
                0 0 0 1px rgba(255, 255, 255, 0.1) inset;
            animation: pulse 3s infinite ease-in-out;
        }}
        
        @keyframes pulse {{
            0%, 100% {{ box-shadow: 0 10px 40px rgba(255, 153, 0, 0.3), 0 0 0 1px rgba(255, 255, 255, 0.1) inset; }}
            50% {{ box-shadow: 0 15px 50px rgba(255, 153, 0, 0.4), 0 0 0 1px rgba(255, 255, 255, 0.15) inset; }}
        }}
        
        .logo-glow {{
            position: absolute;
            inset: -20px;
            background: radial-gradient(circle, rgba(255, 153, 0, 0.2), transparent 70%);
            filter: blur(20px);
            animation: glowPulse 3s infinite ease-in-out;
        }}
        
        @keyframes glowPulse {{
            0%, 100% {{ opacity: 0.5; transform: scale(1); }}
            50% {{ opacity: 0.8; transform: scale(1.1); }}
        }}
        
        h1 {{
            font-size: 32px;
            font-weight: 800;
            margin-bottom: 8px;
            letter-spacing: -0.5px;
            background: linear-gradient(135deg, var(--text-primary), var(--text-secondary));
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
        }}
        
        h1 span {{
            background: linear-gradient(135deg, var(--aws-orange), var(--aws-orange-light));
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
        }}
        
        .subtitle {{
            color: var(--text-secondary);
            font-size: 15px;
            margin-bottom: 32px;
            line-height: 1.6;
        }}
        
        .error-message {{
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 10px;
            background: rgba(239, 68, 68, 0.1);
            border: 1px solid rgba(239, 68, 68, 0.3);
            color: #fca5a5;
            padding: 14px 18px;
            border-radius: 12px;
            margin-bottom: 24px;
            font-size: 14px;
            animation: shake 0.5s ease-in-out;
        }}
        
        @keyframes shake {{
            0%, 100% {{ transform: translateX(0); }}
            20%, 60% {{ transform: translateX(-5px); }}
            40%, 80% {{ transform: translateX(5px); }}
        }}
        
        .google-btn {{
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 14px;
            width: 100%;
            padding: 16px 28px;
            background: linear-gradient(135deg, #ffffff, #f3f4f6);
            border: none;
            border-radius: 14px;
            font-size: 16px;
            font-weight: 600;
            color: #1f2937;
            cursor: pointer;
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
            text-decoration: none;
            box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
            position: relative;
            overflow: hidden;
        }}
        
        .google-btn::before {{
            content: '';
            position: absolute;
            inset: 0;
            background: linear-gradient(135deg, transparent, rgba(255, 255, 255, 0.5), transparent);
            transform: translateX(-100%);
            transition: transform 0.5s;
        }}
        
        .google-btn:hover {{
            transform: translateY(-2px);
            box-shadow: 0 8px 25px rgba(0, 0, 0, 0.15);
        }}
        
        .google-btn:hover::before {{
            transform: translateX(100%);
        }}
        
        .google-btn:active {{
            transform: translateY(0);
        }}
        
        .google-icon {{
            width: 22px;
            height: 22px;
        }}
        
        .divider {{
            display: flex;
            align-items: center;
            margin: 32px 0;
            gap: 16px;
        }}
        
        .divider::before,
        .divider::after {{
            content: '';
            flex: 1;
            height: 1px;
            background: linear-gradient(90deg, transparent, var(--border), transparent);
        }}
        
        .divider span {{
            color: var(--text-muted);
            font-size: 12px;
            text-transform: uppercase;
            letter-spacing: 2px;
        }}
        
        .features {{
            margin-top: 8px;
        }}
        
        .feature-grid {{
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 10px;
        }}
        
        .feature-item {{
            display: flex;
            flex-direction: column;
            align-items: center;
            gap: 6px;
            padding: 14px 8px;
            background: var(--bg-tertiary);
            border: 1px solid var(--border);
            border-radius: 12px;
            transition: all 0.3s ease;
        }}
        
        .feature-item:hover {{
            border-color: var(--border-hover);
            background: rgba(255, 153, 0, 0.05);
            transform: translateY(-2px);
        }}
        
        .feature-icon {{
            font-size: 20px;
        }}
        
        .feature-name {{
            font-size: 10px;
            font-weight: 500;
            color: var(--text-secondary);
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }}
        
        .footer {{
            margin-top: 32px;
            padding-top: 24px;
            border-top: 1px solid var(--border);
        }}
        
        .footer p {{
            font-size: 12px;
            color: var(--text-muted);
        }}
        
        .footer a {{
            color: var(--aws-orange);
            text-decoration: none;
        }}
        
        .footer a:hover {{
            text-decoration: underline;
        }}
    </style>
</head>
<body>
    <div class="bg-gradient"></div>
    <div class="floating-shapes">
        <div class="shape"></div>
        <div class="shape"></div>
        <div class="shape"></div>
    </div>
    
    <div class="login-container">
        <div class="logo-container">
            <div class="logo-glow"></div>
            <div class="logo">☁️</div>
        </div>
        
        <h1>AWS <span>Chat</span></h1>
        <p class="subtitle">Your AI-powered cloud management assistant.<br>Query, analyze, and manage AWS resources naturally.</p>
        
        {error_html}
        
        <a href="/auth/login" class="google-btn">
            <svg class="google-icon" viewBox="0 0 24 24">
                <path fill="#4285F4" d="M22.56 12.25c0-.78-.07-1.53-.2-2.25H12v4.26h5.92c-.26 1.37-1.04 2.53-2.21 3.31v2.77h3.57c2.08-1.92 3.28-4.74 3.28-8.09z"/>
                <path fill="#34A853" d="M12 23c2.97 0 5.46-.98 7.28-2.66l-3.57-2.77c-.98.66-2.23 1.06-3.71 1.06-2.86 0-5.29-1.93-6.16-4.53H2.18v2.84C3.99 20.53 7.7 23 12 23z"/>
                <path fill="#FBBC05" d="M5.84 14.09c-.22-.66-.35-1.36-.35-2.09s.13-1.43.35-2.09V7.07H2.18C1.43 8.55 1 10.22 1 12s.43 3.45 1.18 4.93l2.85-2.22.81-.62z"/>
                <path fill="#EA4335" d="M12 5.38c1.62 0 3.06.56 4.21 1.64l3.15-3.15C17.45 2.09 14.97 1 12 1 7.7 1 3.99 3.47 2.18 7.07l3.66 2.84c.87-2.6 3.3-4.53 6.16-4.53z"/>
            </svg>
            Continue with Google
        </a>
        
        <div class="divider">
            <span>Supported Services</span>
        </div>
        
        <div class="features">
            <div class="feature-grid">
                <div class="feature-item">
                    <span class="feature-icon">💻</span>
                    <span class="feature-name">EC2</span>
                </div>
                <div class="feature-item">
                    <span class="feature-icon">🪣</span>
                    <span class="feature-name">S3</span>
                </div>
                <div class="feature-item">
                    <span class="feature-icon">⚡</span>
                    <span class="feature-name">Lambda</span>
                </div>
                <div class="feature-item">
                    <span class="feature-icon">🗄️</span>
                    <span class="feature-name">RDS</span>
                </div>
                <div class="feature-item">
                    <span class="feature-icon">📊</span>
                    <span class="feature-name">DynamoDB</span>
                </div>
                <div class="feature-item">
                    <span class="feature-icon">📈</span>
                    <span class="feature-name">CloudWatch</span>
                </div>
                <div class="feature-item">
                    <span class="feature-icon">🔐</span>
                    <span class="feature-name">IAM</span>
                </div>
                <div class="feature-item">
                    <span class="feature-icon">💰</span>
                    <span class="feature-name">Costs</span>
                </div>
            </div>
        </div>
        
        <div class="footer">
            <p>Powered by <a href="#">OpenAI GPT</a> & <a href="#">AWS MCP</a></p>
        </div>
    </div>
</body>
</html>
"""


def get_chat_html(user: Dict[str, Any] = None):
    """Return the chat UI HTML."""
    user_name = user.get("name", "User") if user else "User"
    user_email = user.get("email", "") if user else ""
    user_picture = user.get("picture", "") if user else ""
    
    html = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AWS Chat - Cloud Management Assistant</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap" rel="stylesheet">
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
            --bg-primary: #030712;
            --bg-secondary: #0f1729;
            --bg-tertiary: #1e293b;
            --bg-card: rgba(15, 23, 42, 0.8);
            --text-primary: #f1f5f9;
            --text-secondary: #94a3b8;
            --text-muted: #64748b;
            --accent: #ff9900;
            --accent-hover: #ffad33;
            --accent-glow: rgba(255, 153, 0, 0.15);
            --border: rgba(255, 255, 255, 0.08);
            --border-hover: rgba(255, 153, 0, 0.3);
            --success: #10b981;
            --error: #ef4444;
            --aws-orange: #ff9900;
            --gradient-start: #ff9900;
            --gradient-end: #ec7211;
        }
        
        body {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            background: var(--bg-primary);
            color: var(--text-primary);
            height: 100vh;
            display: flex;
            overflow: hidden;
        }
        
        /* Animated background gradient */
        body::before {
            content: '';
            position: fixed;
            inset: 0;
            background: 
                radial-gradient(ellipse 80% 50% at 50% -20%, rgba(255, 153, 0, 0.08), transparent),
                radial-gradient(ellipse 50% 50% at 100% 50%, rgba(255, 153, 0, 0.05), transparent);
            pointer-events: none;
            z-index: 0;
        }
        
        /* Sidebar */
        .sidebar {
            width: 280px;
            background: var(--bg-secondary);
            border-right: 1px solid var(--border);
            display: flex;
            flex-direction: column;
            height: 100vh;
            position: relative;
            z-index: 10;
            backdrop-filter: blur(10px);
        }
        
        .sidebar-header {
            padding: 20px;
            border-bottom: 1px solid var(--border);
        }
        
        .logo {
            display: flex;
            align-items: center;
            gap: 14px;
            margin-bottom: 20px;
        }
        
        .logo-icon {
            width: 44px;
            height: 44px;
            background: linear-gradient(135deg, var(--aws-orange), #ec7211);
            border-radius: 12px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: 700;
            font-size: 20px;
            box-shadow: 0 4px 15px rgba(255, 153, 0, 0.3);
        }
        
        .logo-text {
            font-size: 22px;
            font-weight: 800;
            letter-spacing: -0.5px;
        }
        
        .logo-text span {
            background: linear-gradient(135deg, var(--aws-orange), #ffcc66);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
        }
        
        .new-chat-btn {
            width: 100%;
            padding: 14px 18px;
            background: linear-gradient(135deg, var(--bg-tertiary), rgba(30, 41, 59, 0.8));
            border: 1px solid var(--border);
            border-radius: 12px;
            color: var(--text-primary);
            font-size: 14px;
            font-weight: 600;
            cursor: pointer;
            display: flex;
            align-items: center;
            gap: 10px;
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        }
        
        .new-chat-btn:hover {
            background: linear-gradient(135deg, rgba(255, 153, 0, 0.1), rgba(255, 153, 0, 0.05));
            border-color: var(--border-hover);
            transform: translateY(-1px);
        }
        
        .new-chat-btn svg {
            width: 18px;
            height: 18px;
            stroke: var(--aws-orange);
        }
        
        .conversations {
            flex: 1;
            overflow-y: auto;
            padding: 12px;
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
            margin-bottom: 12px;
        }
        
        .user-profile {
            display: flex;
            align-items: center;
            gap: 12px;
            padding: 12px;
            background: linear-gradient(135deg, var(--bg-tertiary), rgba(30, 41, 59, 0.5));
            border: 1px solid var(--border);
            border-radius: 12px;
            transition: all 0.3s ease;
        }
        
        .user-profile:hover {
            border-color: var(--border-hover);
        }
        
        .user-avatar-img {
            width: 36px;
            height: 36px;
            border-radius: 10px;
            border: 2px solid var(--border);
        }
        
        .user-info {
            flex: 1;
            min-width: 0;
        }
        
        .user-name {
            font-size: 13px;
            font-weight: 600;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
            color: var(--text-primary);
        }
        
        .user-email {
            font-size: 11px;
            color: var(--text-muted);
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        
        .logout-btn {
            padding: 8px;
            background: transparent;
            border: none;
            color: var(--text-muted);
            cursor: pointer;
            border-radius: 8px;
            transition: all 0.3s ease;
            display: flex;
            align-items: center;
            justify-content: center;
        }
        
        .logout-btn:hover {
            background: rgba(239, 68, 68, 0.1);
            color: var(--error);
        }
        
        /* Main Chat Area */
        .main {
            flex: 1;
            display: flex;
            flex-direction: column;
            height: 100vh;
            position: relative;
            z-index: 5;
        }
        
        .chat-header {
            padding: 20px 32px;
            border-bottom: 1px solid var(--border);
            display: flex;
            align-items: center;
            justify-content: space-between;
            background: rgba(15, 23, 42, 0.6);
            backdrop-filter: blur(10px);
        }
        
        .chat-title {
            font-size: 20px;
            font-weight: 700;
            letter-spacing: -0.3px;
            display: flex;
            align-items: center;
            gap: 10px;
        }
        
        .chat-title::before {
            content: '☁️';
            font-size: 24px;
        }
        
        .status-badge {
            display: flex;
            align-items: center;
            gap: 10px;
            padding: 8px 16px;
            background: linear-gradient(135deg, rgba(16, 185, 129, 0.1), rgba(16, 185, 129, 0.05));
            border: 1px solid rgba(16, 185, 129, 0.2);
            border-radius: 24px;
            font-size: 13px;
            font-weight: 500;
            color: #10b981;
        }
        
        .status-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: var(--success);
            animation: statusPulse 2s infinite ease-in-out;
        }
        
        @keyframes statusPulse {
            0%, 100% { opacity: 1; box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.4); }
            50% { opacity: 0.8; box-shadow: 0 0 0 4px rgba(16, 185, 129, 0); }
        }
        
        .messages-container {
            flex: 1;
            overflow-y: auto;
            padding: 32px;
            scroll-behavior: smooth;
        }
        
        .message {
            max-width: 860px;
            margin: 0 auto 28px;
            display: flex;
            gap: 18px;
            animation: messageSlide 0.3s ease-out;
        }
        
        @keyframes messageSlide {
            from { opacity: 0; transform: translateY(10px); }
            to { opacity: 1; transform: translateY(0); }
        }
        
        .message-avatar {
            width: 40px;
            height: 40px;
            border-radius: 12px;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
            font-size: 16px;
            font-weight: 600;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.2);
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
            border-radius: 8px;
            overflow: hidden;
        }
        
        .message-text th, .message-text td {
            padding: 12px 14px;
            border: 1px solid var(--border);
            text-align: left;
        }
        
        .message-text th {
            background: var(--bg-tertiary);
            font-weight: 600;
            color: var(--text-primary);
        }
        
        .tools-used {
            margin-top: 16px;
            padding: 14px 16px;
            background: linear-gradient(135deg, rgba(255, 153, 0, 0.08), rgba(255, 153, 0, 0.02));
            border: 1px solid rgba(255, 153, 0, 0.15);
            border-radius: 12px;
            font-size: 13px;
        }
        
        .tools-label {
            color: var(--aws-orange);
            font-weight: 600;
            margin-bottom: 8px;
            display: flex;
            align-items: center;
            gap: 6px;
        }
        
        .tool-tag {
            display: inline-block;
            padding: 5px 10px;
            background: var(--bg-tertiary);
            border: 1px solid var(--border);
            border-radius: 6px;
            margin: 3px 6px 3px 0;
            font-family: 'Monaco', 'Menlo', monospace;
            font-size: 11px;
            color: var(--aws-orange);
            transition: all 0.2s ease;
        }
        
        .tool-tag:hover {
            background: rgba(255, 153, 0, 0.1);
            border-color: var(--border-hover);
        }
        
        /* Input Area */
        .input-container {
            padding: 24px 32px;
            border-top: 1px solid var(--border);
            background: rgba(15, 23, 42, 0.6);
            backdrop-filter: blur(10px);
        }
        
        .input-wrapper {
            max-width: 860px;
            margin: 0 auto;
            position: relative;
        }
        
        .chat-input {
            width: 100%;
            padding: 18px 65px 18px 24px;
            background: var(--bg-secondary);
            border: 1px solid var(--border);
            border-radius: 16px;
            color: var(--text-primary);
            font-size: 15px;
            font-family: inherit;
            resize: none;
            min-height: 60px;
            max-height: 200px;
            outline: none;
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.2);
        }
        
        .chat-input:focus {
            border-color: var(--aws-orange);
            box-shadow: 0 4px 25px rgba(0, 0, 0, 0.3), 0 0 0 3px rgba(255, 153, 0, 0.1);
        }
        
        .chat-input::placeholder {
            color: var(--text-muted);
        }
        
        .send-btn {
            position: absolute;
            right: 14px;
            bottom: 14px;
            width: 40px;
            height: 40px;
            background: linear-gradient(135deg, var(--aws-orange), var(--gradient-end));
            border: none;
            border-radius: 10px;
            color: white;
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: center;
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
            box-shadow: 0 4px 15px rgba(255, 153, 0, 0.3);
        }
        
        .send-btn:hover {
            transform: scale(1.05);
            box-shadow: 0 6px 20px rgba(255, 153, 0, 0.4);
        }
        
        .send-btn:disabled {
            background: var(--bg-tertiary);
            cursor: not-allowed;
            box-shadow: none;
            transform: none;
        }
        
        .input-hint {
            text-align: center;
            margin-top: 14px;
            font-size: 12px;
            color: var(--text-muted);
        }
        
        /* Welcome Screen */
        .welcome {
            flex: 1;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            padding: 40px;
            animation: fadeIn 0.5s ease-out;
        }
        
        @keyframes fadeIn {
            from { opacity: 0; }
            to { opacity: 1; }
        }
        
        .welcome-icon {
            width: 100px;
            height: 100px;
            background: linear-gradient(135deg, var(--aws-orange), #ec7211);
            border-radius: 28px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 48px;
            margin-bottom: 28px;
            box-shadow: 0 15px 40px rgba(255, 153, 0, 0.3);
            animation: float 3s ease-in-out infinite;
        }
        
        @keyframes float {
            0%, 100% { transform: translateY(0); }
            50% { transform: translateY(-10px); }
        }
        
        .welcome-title {
            font-size: 36px;
            font-weight: 800;
            margin-bottom: 12px;
            letter-spacing: -0.5px;
            background: linear-gradient(135deg, var(--text-primary), var(--text-secondary));
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
        }
        
        .welcome-subtitle {
            color: var(--text-secondary);
            font-size: 17px;
            margin-bottom: 40px;
            text-align: center;
            max-width: 520px;
            line-height: 1.6;
        }
        
        .suggestions {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 16px;
            max-width: 720px;
        }
        
        .suggestion {
            padding: 20px;
            background: linear-gradient(135deg, var(--bg-secondary), rgba(15, 23, 42, 0.6));
            border: 1px solid var(--border);
            border-radius: 16px;
            cursor: pointer;
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
            backdrop-filter: blur(10px);
        }
        
        .suggestion:hover {
            border-color: var(--border-hover);
            background: linear-gradient(135deg, rgba(255, 153, 0, 0.08), rgba(255, 153, 0, 0.02));
            transform: translateY(-3px);
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.2);
        }
        
        .suggestion-icon {
            font-size: 28px;
            margin-bottom: 12px;
        }
        
        .suggestion-text {
            font-size: 14px;
            font-weight: 500;
            color: var(--text-secondary);
            line-height: 1.4;
        }
        
        /* Loading */
        .typing-indicator {
            display: flex;
            gap: 8px;
            padding: 14px 18px;
        }
        
        .typing-dot {
            width: 10px;
            height: 10px;
            background: linear-gradient(135deg, var(--aws-orange), #ffcc66);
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
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                    <line x1="12" y1="5" x2="12" y2="19"/>
                    <line x1="5" y1="12" x2="19" y2="12"/>
                </svg>
                New Chat
            </button>
        </div>
        <div class="conversations" id="conversations">
            <!-- Conversations will be listed here -->
        </div>
        <div class="sidebar-footer">
            <select class="model-selector" id="modelSelector">
                <option value="gemini-2.5-flash" selected>Gemini 2.5 Flash</option>
                <option value="gpt-4o">GPT-4o</option>
                <option value="gpt-4">GPT-4 Turbo</option>
                <option value="claude-3-sonnet">Claude 3 Sonnet</option>
            </select>
            <div class="user-profile">
                <img src="USER_PICTURE_PLACEHOLDER" alt="Profile" class="user-avatar-img" onerror="this.style.display='none'">
                <div class="user-info">
                    <div class="user-name">USER_NAME_PLACEHOLDER</div>
                    <div class="user-email">USER_EMAIL_PLACEHOLDER</div>
                </div>
                <a href="/auth/logout" class="logout-btn" title="Logout">
                    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                        <path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4"/>
                        <polyline points="16 17 21 12 16 7"/>
                        <line x1="21" y1="12" x2="9" y2="12"/>
                    </svg>
                </a>
            </div>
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
    # Replace placeholders with user data
    html = html.replace("USER_NAME_PLACEHOLDER", user_name)
    html = html.replace("USER_EMAIL_PLACEHOLDER", user_email)
    html = html.replace("USER_PICTURE_PLACEHOLDER", user_picture or "")
    
    return html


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
    ║  - GEMINI_API_KEY (for Gemini 2.5 Flash)               ║
    ║  - OPENAI_API_KEY (optional, for GPT-4)                ║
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
