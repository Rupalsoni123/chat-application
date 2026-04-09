# AWS Chat Application ☁️

A ChatGPT-like interface for managing your AWS infrastructure using natural language. Built with Python, FastAPI, and MCP (Model Context Protocol).

![AWS Chat Application](https://img.shields.io/badge/AWS-Chat%20Application-FF9900?style=for-the-badge&logo=amazon-aws)

## ✨ Features

- **ChatGPT-like UI** - Modern, responsive chat interface
- **50+ AWS Tools** - Comprehensive AWS service coverage
- **MCP Integration** - Built on Model Context Protocol for extensibility
- **Multi-LLM Support** - Works with OpenAI GPT-4 and Anthropic Claude
- **Real-time AWS Data** - Fetch live information from your AWS account

## 🏗️ Supported AWS Services

| Service | Capabilities |
|---------|-------------|
| **EC2** | List/start/stop instances, VPCs, security groups, subnets |
| **S3** | List buckets, objects, get object content |
| **Lambda** | List/invoke functions, get function details |
| **RDS** | List instances, clusters, get database details |
| **DynamoDB** | List/describe tables, scan items |
| **IAM** | List users, roles, policies |
| **CloudWatch** | Metrics, alarms, log groups, log events |
| **ECS** | Clusters, services, tasks |
| **EKS** | Clusters and their details |
| **SNS/SQS** | Topics, subscriptions, queues |
| **Cost Explorer** | Cost analysis and forecasts |
| **Route53** | Hosted zones and DNS records |
| **Secrets Manager** | List and retrieve secrets |
| **SSM** | Parameter store management |
| **CloudFormation** | Stacks and resources |
| **ELB** | Load balancers, target groups |
| **Auto Scaling** | Auto scaling groups |

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- [uv](https://github.com/astral-sh/uv) package manager
- AWS credentials configured
- OpenAI or Anthropic API key

### Installation

1. **Clone the repository**
   ```bash
   cd chat-application
   ```

2. **Install dependencies**
   ```bash
   uv sync
   ```

3. **Configure environment variables**
   
   Copy the example env file and add your credentials:
   ```bash
   cp .env.example .env
   ```
   
   Edit `.env` and add:
   ```env
   # At least one LLM API key
   OPENAI_API_KEY=sk-your-openai-key
   # or
   ANTHROPIC_API_KEY=sk-ant-your-anthropic-key
   
   # AWS Credentials
   AWS_ACCESS_KEY_ID=your-access-key
   AWS_SECRET_ACCESS_KEY=your-secret-key
   AWS_DEFAULT_REGION=us-east-1
   ```

4. **Run the application**
   ```bash
   uv run aws-chat-app
   ```

5. **Open in browser**
   
   Navigate to http://localhost:8000

## 🐳 Docker Deployment

### Using Docker Compose (Recommended)

1. **Configure environment variables**
   ```bash
   cp .env.example .env
   # Edit .env with your credentials
   ```

2. **Build and run**
   ```bash
   docker-compose up -d
   ```

3. **Access the application**
   
   Open http://localhost:8080 in your browser

4. **View logs**
   ```bash
   docker-compose logs -f
   ```

5. **Stop the application**
   ```bash
   docker-compose down
   ```

### Using Docker directly

1. **Build the image**
   ```bash
   docker build -t aws-chat-app .
   ```

2. **Run the container**
   ```bash
   docker run -d \
     --name aws-chat-app \
     -p 8080:8080 \
     -e OPENAI_API_KEY=your-openai-key \
     -e AWS_ACCESS_KEY_ID=your-access-key \
     -e AWS_SECRET_ACCESS_KEY=your-secret-key \
     -e AWS_DEFAULT_REGION=us-east-1 \
     aws-chat-app
   ```

3. **Access the application**
   
   Open http://localhost:8080 in your browser
   ```

5. **Open in browser**
   
   Navigate to http://localhost:8000

## 💬 Example Queries

Try asking the chat assistant:

- "List all my EC2 instances"
- "Show me my S3 buckets"
- "What Lambda functions do I have?"
- "How much have I spent on AWS this month?"
- "Start the instance i-1234567890abcdef0"
- "What are my running ECS tasks?"
- "Show me CloudWatch alarms in ALARM state"
- "List my RDS databases"
- "What IAM users exist in my account?"

## 🔧 Running the MCP Server Standalone

You can also run the MCP server directly for use with other MCP clients:

```bash
uv run aws-mcp-server
```

## 📁 Project Structure

```
chat-application/
├── src/
│   └── aws_mcp_server/
│       ├── __init__.py
│       ├── server.py      # MCP server with AWS tools
│       └── app.py         # FastAPI web application
├── .env                   # Environment variables
├── .env.example           # Example environment file
├── pyproject.toml         # Project configuration
├── README.md              # This file
└── .vscode/
    └── mcp.json           # VS Code MCP configuration
```

## 🔐 AWS Permissions

The application requires AWS credentials with appropriate permissions. Here's a sample IAM policy:

```json
{
    "Version": "2012-10-17",
    "Statement": [
        {
            "Effect": "Allow",
            "Action": [
                "ec2:Describe*",
                "ec2:StartInstances",
                "ec2:StopInstances",
                "s3:List*",
                "s3:Get*",
                "lambda:List*",
                "lambda:Get*",
                "lambda:InvokeFunction",
                "rds:Describe*",
                "dynamodb:List*",
                "dynamodb:Describe*",
                "dynamodb:Scan",
                "iam:List*",
                "iam:Get*",
                "cloudwatch:Describe*",
                "cloudwatch:Get*",
                "logs:Describe*",
                "logs:GetLogEvents",
                "ecs:List*",
                "ecs:Describe*",
                "eks:List*",
                "eks:Describe*",
                "sns:List*",
                "sqs:List*",
                "sqs:GetQueueAttributes",
                "ce:GetCostAndUsage",
                "ce:GetCostForecast",
                "route53:List*",
                "secretsmanager:List*",
                "secretsmanager:GetSecretValue",
                "ssm:Describe*",
                "ssm:GetParameter*",
                "cloudformation:List*",
                "cloudformation:Describe*",
                "elasticloadbalancing:Describe*",
                "autoscaling:Describe*",
                "sts:GetCallerIdentity"
            ],
            "Resource": "*"
        }
    ]
}
```

## 🛠️ Development

### Running in Development Mode

```bash
uv run aws-chat-app --reload
```

### Adding New AWS Tools

1. Add the tool definition to `handle_list_tools()` in `server.py`
2. Add the tool implementation to `execute_aws_tool()` in `server.py`
3. The tool will automatically be available in the chat

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

MIT License - feel free to use this project for your own purposes.

## ⚠️ Security Notice

- Never commit your `.env` file with real credentials
- Use IAM roles with least privilege principle
- Consider using AWS SSO or temporary credentials for production