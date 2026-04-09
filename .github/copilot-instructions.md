<!-- Use this file to provide workspace-specific custom instructions to Copilot. For more details, visit https://code.visualstudio.com/docs/copilot/copilot-customization#_use-a-githubcopilotinstructionsmd-file -->

# AWS Chat Application

This is a Python-based MCP (Model Context Protocol) server project that provides AWS tools integration with a ChatGPT-like chat interface.

## Project Structure

- `src/aws_mcp_server/server.py` - MCP server with AWS tools
- `src/aws_mcp_server/app.py` - FastAPI web application with chat UI
- `.env` - Environment variables for AWS and LLM API keys

## Key Technologies

- **MCP (Model Context Protocol)** - For tool integration
- **FastAPI** - Web framework for the chat API
- **boto3** - AWS SDK for Python
- **OpenAI/Anthropic** - LLM providers for chat

## AWS Services Supported

- EC2 (instances, VPCs, security groups, subnets)
- S3 (buckets, objects)
- Lambda (functions)
- RDS (databases)
- DynamoDB (tables)
- IAM (users, roles, policies)
- CloudWatch (metrics, alarms, logs)
- ECS/EKS (container services)
- SNS/SQS (messaging)
- Cost Explorer (billing)
- And more...

## SDK Reference

For more info and examples about MCP: https://modelcontextprotocol.io/llms-full.txt
Python MCP SDK: https://github.com/modelcontextprotocol/create-python-server
