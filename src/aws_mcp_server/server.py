"""
AWS MCP Server - Provides tools for interacting with all AWS services
"""
import asyncio
import json
import os
from typing import Any, Optional
from datetime import datetime, timedelta

# Load environment variables from .env file
from dotenv import load_dotenv
load_dotenv()

from mcp.server.models import InitializationOptions
import mcp.types as types
from mcp.server import NotificationOptions, Server
from pydantic import AnyUrl
import mcp.server.stdio

import boto3
from botocore.exceptions import ClientError, NoCredentialsError

server = Server("aws-mcp-server")

# Helper function to get AWS client
def get_aws_client(service_name: str, region: Optional[str] = None):
    """Get an AWS client for the specified service."""
    try:
        # Use credentials from environment variables
        aws_access_key = os.getenv("AWS_ACCESS_KEY_ID")
        aws_secret_key = os.getenv("AWS_SECRET_ACCESS_KEY")
        aws_region = region or os.getenv("AWS_DEFAULT_REGION", "us-east-1")
        
        if aws_access_key and aws_secret_key:
            return boto3.client(
                service_name,
                region_name=aws_region,
                aws_access_key_id=aws_access_key,
                aws_secret_access_key=aws_secret_key
            )
        else:
            # Fall back to default credential chain
            return boto3.client(service_name, region_name=aws_region)
    except NoCredentialsError:
        raise Exception("AWS credentials not configured. Please set AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY environment variables.")

def serialize_datetime(obj):
    """Helper to serialize datetime objects in JSON."""
    if isinstance(obj, datetime):
        return obj.isoformat()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")

def safe_json_dumps(data: Any) -> str:
    """Safely convert data to JSON string."""
    return json.dumps(data, default=serialize_datetime, indent=2)


@server.list_tools()
async def handle_list_tools() -> list[types.Tool]:
    """List all available AWS tools."""
    return [
        # EC2 Tools
        types.Tool(
            name="ec2_list_instances",
            description="List all EC2 instances with their details (ID, type, state, IP addresses, tags)",
            inputSchema={
                "type": "object",
                "properties": {
                    "region": {"type": "string", "description": "AWS region (e.g., us-east-1)"},
                    "filters": {"type": "object", "description": "Optional filters (e.g., {'instance-state-name': ['running']})"}
                },
                "required": []
            }
        ),
        types.Tool(
            name="ec2_start_instance",
            description="Start an EC2 instance",
            inputSchema={
                "type": "object",
                "properties": {
                    "instance_id": {"type": "string", "description": "The EC2 instance ID"},
                    "region": {"type": "string", "description": "AWS region"}
                },
                "required": ["instance_id"]
            }
        ),
        types.Tool(
            name="ec2_stop_instance",
            description="Stop an EC2 instance",
            inputSchema={
                "type": "object",
                "properties": {
                    "instance_id": {"type": "string", "description": "The EC2 instance ID"},
                    "region": {"type": "string", "description": "AWS region"}
                },
                "required": ["instance_id"]
            }
        ),
        types.Tool(
            name="ec2_describe_instance",
            description="Get detailed information about a specific EC2 instance",
            inputSchema={
                "type": "object",
                "properties": {
                    "instance_id": {"type": "string", "description": "The EC2 instance ID"},
                    "region": {"type": "string", "description": "AWS region"}
                },
                "required": ["instance_id"]
            }
        ),
        types.Tool(
            name="ec2_list_security_groups",
            description="List all security groups with their rules",
            inputSchema={
                "type": "object",
                "properties": {
                    "region": {"type": "string", "description": "AWS region"},
                    "vpc_id": {"type": "string", "description": "Optional VPC ID to filter"}
                },
                "required": []
            }
        ),
        types.Tool(
            name="ec2_list_vpcs",
            description="List all VPCs with their details",
            inputSchema={
                "type": "object",
                "properties": {
                    "region": {"type": "string", "description": "AWS region"}
                },
                "required": []
            }
        ),
        types.Tool(
            name="ec2_list_subnets",
            description="List all subnets",
            inputSchema={
                "type": "object",
                "properties": {
                    "region": {"type": "string", "description": "AWS region"},
                    "vpc_id": {"type": "string", "description": "Optional VPC ID to filter"}
                },
                "required": []
            }
        ),
        
        # S3 Tools
        types.Tool(
            name="s3_list_buckets",
            description="List all S3 buckets",
            inputSchema={
                "type": "object",
                "properties": {},
                "required": []
            }
        ),
        types.Tool(
            name="s3_list_objects",
            description="List objects in an S3 bucket",
            inputSchema={
                "type": "object",
                "properties": {
                    "bucket": {"type": "string", "description": "S3 bucket name"},
                    "prefix": {"type": "string", "description": "Optional prefix to filter objects"},
                    "max_keys": {"type": "integer", "description": "Maximum number of keys to return (default: 100)"}
                },
                "required": ["bucket"]
            }
        ),
        types.Tool(
            name="s3_get_bucket_info",
            description="Get detailed information about an S3 bucket (location, versioning, encryption)",
            inputSchema={
                "type": "object",
                "properties": {
                    "bucket": {"type": "string", "description": "S3 bucket name"}
                },
                "required": ["bucket"]
            }
        ),
        types.Tool(
            name="s3_get_object_content",
            description="Get the content of a text-based object from S3",
            inputSchema={
                "type": "object",
                "properties": {
                    "bucket": {"type": "string", "description": "S3 bucket name"},
                    "key": {"type": "string", "description": "Object key"}
                },
                "required": ["bucket", "key"]
            }
        ),
        
        # Lambda Tools
        types.Tool(
            name="lambda_list_functions",
            description="List all Lambda functions",
            inputSchema={
                "type": "object",
                "properties": {
                    "region": {"type": "string", "description": "AWS region"}
                },
                "required": []
            }
        ),
        types.Tool(
            name="lambda_get_function",
            description="Get detailed information about a Lambda function",
            inputSchema={
                "type": "object",
                "properties": {
                    "function_name": {"type": "string", "description": "Lambda function name or ARN"},
                    "region": {"type": "string", "description": "AWS region"}
                },
                "required": ["function_name"]
            }
        ),
        types.Tool(
            name="lambda_invoke",
            description="Invoke a Lambda function",
            inputSchema={
                "type": "object",
                "properties": {
                    "function_name": {"type": "string", "description": "Lambda function name or ARN"},
                    "payload": {"type": "object", "description": "JSON payload to send to the function"},
                    "region": {"type": "string", "description": "AWS region"}
                },
                "required": ["function_name"]
            }
        ),
        
        # RDS Tools
        types.Tool(
            name="rds_list_instances",
            description="List all RDS database instances",
            inputSchema={
                "type": "object",
                "properties": {
                    "region": {"type": "string", "description": "AWS region"}
                },
                "required": []
            }
        ),
        types.Tool(
            name="rds_describe_instance",
            description="Get detailed information about an RDS instance",
            inputSchema={
                "type": "object",
                "properties": {
                    "db_instance_identifier": {"type": "string", "description": "RDS instance identifier"},
                    "region": {"type": "string", "description": "AWS region"}
                },
                "required": ["db_instance_identifier"]
            }
        ),
        types.Tool(
            name="rds_list_clusters",
            description="List all RDS clusters (Aurora)",
            inputSchema={
                "type": "object",
                "properties": {
                    "region": {"type": "string", "description": "AWS region"}
                },
                "required": []
            }
        ),
        
        # DynamoDB Tools
        types.Tool(
            name="dynamodb_list_tables",
            description="List all DynamoDB tables",
            inputSchema={
                "type": "object",
                "properties": {
                    "region": {"type": "string", "description": "AWS region"}
                },
                "required": []
            }
        ),
        types.Tool(
            name="dynamodb_describe_table",
            description="Get detailed information about a DynamoDB table",
            inputSchema={
                "type": "object",
                "properties": {
                    "table_name": {"type": "string", "description": "DynamoDB table name"},
                    "region": {"type": "string", "description": "AWS region"}
                },
                "required": ["table_name"]
            }
        ),
        types.Tool(
            name="dynamodb_scan_table",
            description="Scan items in a DynamoDB table",
            inputSchema={
                "type": "object",
                "properties": {
                    "table_name": {"type": "string", "description": "DynamoDB table name"},
                    "limit": {"type": "integer", "description": "Maximum number of items to return"},
                    "region": {"type": "string", "description": "AWS region"}
                },
                "required": ["table_name"]
            }
        ),
        
        # IAM Tools
        types.Tool(
            name="iam_list_users",
            description="List all IAM users",
            inputSchema={
                "type": "object",
                "properties": {},
                "required": []
            }
        ),
        types.Tool(
            name="iam_list_roles",
            description="List all IAM roles",
            inputSchema={
                "type": "object",
                "properties": {},
                "required": []
            }
        ),
        types.Tool(
            name="iam_list_policies",
            description="List IAM policies",
            inputSchema={
                "type": "object",
                "properties": {
                    "scope": {"type": "string", "description": "Scope: 'All', 'AWS', or 'Local'", "default": "Local"}
                },
                "required": []
            }
        ),
        types.Tool(
            name="iam_get_user",
            description="Get detailed information about an IAM user",
            inputSchema={
                "type": "object",
                "properties": {
                    "user_name": {"type": "string", "description": "IAM user name"}
                },
                "required": ["user_name"]
            }
        ),
        types.Tool(
            name="iam_get_role",
            description="Get detailed information about an IAM role",
            inputSchema={
                "type": "object",
                "properties": {
                    "role_name": {"type": "string", "description": "IAM role name"}
                },
                "required": ["role_name"]
            }
        ),
        
        # CloudWatch Tools
        types.Tool(
            name="cloudwatch_list_alarms",
            description="List CloudWatch alarms",
            inputSchema={
                "type": "object",
                "properties": {
                    "region": {"type": "string", "description": "AWS region"},
                    "state": {"type": "string", "description": "Filter by alarm state: OK, ALARM, INSUFFICIENT_DATA"}
                },
                "required": []
            }
        ),
        types.Tool(
            name="cloudwatch_get_metrics",
            description="Get CloudWatch metrics for a resource",
            inputSchema={
                "type": "object",
                "properties": {
                    "namespace": {"type": "string", "description": "CloudWatch namespace (e.g., AWS/EC2, AWS/RDS)"},
                    "metric_name": {"type": "string", "description": "Metric name (e.g., CPUUtilization)"},
                    "dimensions": {"type": "array", "items": {"type": "object"}, "description": "List of dimensions [{Name, Value}]"},
                    "period": {"type": "integer", "description": "Period in seconds (default: 300)"},
                    "hours": {"type": "integer", "description": "Number of hours of data to retrieve (default: 1)"},
                    "region": {"type": "string", "description": "AWS region"}
                },
                "required": ["namespace", "metric_name", "dimensions"]
            }
        ),
        types.Tool(
            name="cloudwatch_get_log_groups",
            description="List CloudWatch log groups",
            inputSchema={
                "type": "object",
                "properties": {
                    "region": {"type": "string", "description": "AWS region"},
                    "prefix": {"type": "string", "description": "Log group name prefix"}
                },
                "required": []
            }
        ),
        types.Tool(
            name="cloudwatch_get_log_events",
            description="Get log events from a CloudWatch log group",
            inputSchema={
                "type": "object",
                "properties": {
                    "log_group_name": {"type": "string", "description": "Log group name"},
                    "log_stream_name": {"type": "string", "description": "Log stream name"},
                    "limit": {"type": "integer", "description": "Maximum number of events (default: 50)"},
                    "region": {"type": "string", "description": "AWS region"}
                },
                "required": ["log_group_name", "log_stream_name"]
            }
        ),
        
        # ECS Tools
        types.Tool(
            name="ecs_list_clusters",
            description="List all ECS clusters",
            inputSchema={
                "type": "object",
                "properties": {
                    "region": {"type": "string", "description": "AWS region"}
                },
                "required": []
            }
        ),
        types.Tool(
            name="ecs_list_services",
            description="List services in an ECS cluster",
            inputSchema={
                "type": "object",
                "properties": {
                    "cluster": {"type": "string", "description": "ECS cluster name or ARN"},
                    "region": {"type": "string", "description": "AWS region"}
                },
                "required": ["cluster"]
            }
        ),
        types.Tool(
            name="ecs_list_tasks",
            description="List tasks in an ECS cluster",
            inputSchema={
                "type": "object",
                "properties": {
                    "cluster": {"type": "string", "description": "ECS cluster name or ARN"},
                    "service": {"type": "string", "description": "Optional service name to filter tasks"},
                    "region": {"type": "string", "description": "AWS region"}
                },
                "required": ["cluster"]
            }
        ),
        types.Tool(
            name="ecs_describe_service",
            description="Get detailed information about an ECS service",
            inputSchema={
                "type": "object",
                "properties": {
                    "cluster": {"type": "string", "description": "ECS cluster name or ARN"},
                    "service": {"type": "string", "description": "Service name or ARN"},
                    "region": {"type": "string", "description": "AWS region"}
                },
                "required": ["cluster", "service"]
            }
        ),
        
        # EKS Tools
        types.Tool(
            name="eks_list_clusters",
            description="List all EKS clusters",
            inputSchema={
                "type": "object",
                "properties": {
                    "region": {"type": "string", "description": "AWS region"}
                },
                "required": []
            }
        ),
        types.Tool(
            name="eks_describe_cluster",
            description="Get detailed information about an EKS cluster",
            inputSchema={
                "type": "object",
                "properties": {
                    "cluster_name": {"type": "string", "description": "EKS cluster name"},
                    "region": {"type": "string", "description": "AWS region"}
                },
                "required": ["cluster_name"]
            }
        ),
        
        # SNS Tools
        types.Tool(
            name="sns_list_topics",
            description="List all SNS topics",
            inputSchema={
                "type": "object",
                "properties": {
                    "region": {"type": "string", "description": "AWS region"}
                },
                "required": []
            }
        ),
        types.Tool(
            name="sns_list_subscriptions",
            description="List SNS subscriptions",
            inputSchema={
                "type": "object",
                "properties": {
                    "topic_arn": {"type": "string", "description": "Optional topic ARN to filter subscriptions"},
                    "region": {"type": "string", "description": "AWS region"}
                },
                "required": []
            }
        ),
        
        # SQS Tools
        types.Tool(
            name="sqs_list_queues",
            description="List all SQS queues",
            inputSchema={
                "type": "object",
                "properties": {
                    "region": {"type": "string", "description": "AWS region"},
                    "prefix": {"type": "string", "description": "Queue name prefix"}
                },
                "required": []
            }
        ),
        types.Tool(
            name="sqs_get_queue_attributes",
            description="Get attributes of an SQS queue",
            inputSchema={
                "type": "object",
                "properties": {
                    "queue_url": {"type": "string", "description": "SQS queue URL"},
                    "region": {"type": "string", "description": "AWS region"}
                },
                "required": ["queue_url"]
            }
        ),
        
        # Cost Explorer Tools
        types.Tool(
            name="cost_get_cost_and_usage",
            description="Get AWS cost and usage data",
            inputSchema={
                "type": "object",
                "properties": {
                    "days": {"type": "integer", "description": "Number of days to look back (default: 30)"},
                    "granularity": {"type": "string", "description": "DAILY or MONTHLY (default: DAILY)"},
                    "group_by": {"type": "string", "description": "Group by: SERVICE, REGION, LINKED_ACCOUNT, etc."}
                },
                "required": []
            }
        ),
        types.Tool(
            name="cost_get_forecast",
            description="Get cost forecast",
            inputSchema={
                "type": "object",
                "properties": {
                    "days": {"type": "integer", "description": "Number of days to forecast (default: 30)"},
                    "granularity": {"type": "string", "description": "DAILY or MONTHLY (default: MONTHLY)"}
                },
                "required": []
            }
        ),
        
        # Route53 Tools
        types.Tool(
            name="route53_list_hosted_zones",
            description="List all Route53 hosted zones",
            inputSchema={
                "type": "object",
                "properties": {},
                "required": []
            }
        ),
        types.Tool(
            name="route53_list_records",
            description="List DNS records in a hosted zone",
            inputSchema={
                "type": "object",
                "properties": {
                    "hosted_zone_id": {"type": "string", "description": "Hosted zone ID"}
                },
                "required": ["hosted_zone_id"]
            }
        ),
        
        # Secrets Manager Tools
        types.Tool(
            name="secrets_list",
            description="List all secrets in Secrets Manager",
            inputSchema={
                "type": "object",
                "properties": {
                    "region": {"type": "string", "description": "AWS region"}
                },
                "required": []
            }
        ),
        types.Tool(
            name="secrets_get_value",
            description="Get the value of a secret",
            inputSchema={
                "type": "object",
                "properties": {
                    "secret_id": {"type": "string", "description": "Secret name or ARN"},
                    "region": {"type": "string", "description": "AWS region"}
                },
                "required": ["secret_id"]
            }
        ),
        
        # SSM Parameter Store Tools
        types.Tool(
            name="ssm_list_parameters",
            description="List SSM parameters",
            inputSchema={
                "type": "object",
                "properties": {
                    "region": {"type": "string", "description": "AWS region"},
                    "path": {"type": "string", "description": "Parameter path prefix"}
                },
                "required": []
            }
        ),
        types.Tool(
            name="ssm_get_parameter",
            description="Get an SSM parameter value",
            inputSchema={
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Parameter name"},
                    "region": {"type": "string", "description": "AWS region"},
                    "with_decryption": {"type": "boolean", "description": "Decrypt SecureString parameters"}
                },
                "required": ["name"]
            }
        ),
        
        # CloudFormation Tools
        types.Tool(
            name="cloudformation_list_stacks",
            description="List CloudFormation stacks",
            inputSchema={
                "type": "object",
                "properties": {
                    "region": {"type": "string", "description": "AWS region"},
                    "status_filter": {"type": "array", "items": {"type": "string"}, "description": "Filter by stack status"}
                },
                "required": []
            }
        ),
        types.Tool(
            name="cloudformation_describe_stack",
            description="Get detailed information about a CloudFormation stack",
            inputSchema={
                "type": "object",
                "properties": {
                    "stack_name": {"type": "string", "description": "Stack name or ID"},
                    "region": {"type": "string", "description": "AWS region"}
                },
                "required": ["stack_name"]
            }
        ),
        types.Tool(
            name="cloudformation_list_stack_resources",
            description="List resources in a CloudFormation stack",
            inputSchema={
                "type": "object",
                "properties": {
                    "stack_name": {"type": "string", "description": "Stack name or ID"},
                    "region": {"type": "string", "description": "AWS region"}
                },
                "required": ["stack_name"]
            }
        ),
        
        # Elastic Load Balancer Tools
        types.Tool(
            name="elb_list_load_balancers",
            description="List all load balancers (ALB, NLB, Classic)",
            inputSchema={
                "type": "object",
                "properties": {
                    "region": {"type": "string", "description": "AWS region"}
                },
                "required": []
            }
        ),
        types.Tool(
            name="elb_describe_target_groups",
            description="Describe target groups for a load balancer",
            inputSchema={
                "type": "object",
                "properties": {
                    "load_balancer_arn": {"type": "string", "description": "Load balancer ARN"},
                    "region": {"type": "string", "description": "AWS region"}
                },
                "required": []
            }
        ),
        
        # Auto Scaling Tools
        types.Tool(
            name="autoscaling_list_groups",
            description="List Auto Scaling groups",
            inputSchema={
                "type": "object",
                "properties": {
                    "region": {"type": "string", "description": "AWS region"}
                },
                "required": []
            }
        ),
        types.Tool(
            name="autoscaling_describe_group",
            description="Get detailed information about an Auto Scaling group",
            inputSchema={
                "type": "object",
                "properties": {
                    "group_name": {"type": "string", "description": "Auto Scaling group name"},
                    "region": {"type": "string", "description": "AWS region"}
                },
                "required": ["group_name"]
            }
        ),
        
        # STS Tools
        types.Tool(
            name="sts_get_caller_identity",
            description="Get the AWS account ID and IAM user/role details of the caller",
            inputSchema={
                "type": "object",
                "properties": {},
                "required": []
            }
        ),
        
        # General AWS Info
        types.Tool(
            name="aws_get_regions",
            description="Get list of all available AWS regions",
            inputSchema={
                "type": "object",
                "properties": {},
                "required": []
            }
        ),
    ]


@server.call_tool()
async def handle_call_tool(name: str, arguments: dict | None) -> list[types.TextContent]:
    """Handle tool execution requests."""
    arguments = arguments or {}
    
    try:
        result = await execute_aws_tool(name, arguments)
        return [types.TextContent(type="text", text=safe_json_dumps(result))]
    except ClientError as e:
        error_message = f"AWS Error: {e.response['Error']['Message']}"
        return [types.TextContent(type="text", text=json.dumps({"error": error_message}))]
    except Exception as e:
        return [types.TextContent(type="text", text=json.dumps({"error": str(e)}))]


async def execute_aws_tool(name: str, arguments: dict) -> Any:
    """Execute the appropriate AWS tool based on name."""
    region = arguments.get("region")
    
    # EC2 Tools
    if name == "ec2_list_instances":
        ec2 = get_aws_client("ec2", region)
        filters = arguments.get("filters", {})
        filter_list = [{"Name": k, "Values": v if isinstance(v, list) else [v]} for k, v in filters.items()]
        response = ec2.describe_instances(Filters=filter_list) if filter_list else ec2.describe_instances()
        instances = []
        for reservation in response["Reservations"]:
            for instance in reservation["Instances"]:
                instances.append({
                    "InstanceId": instance["InstanceId"],
                    "InstanceType": instance["InstanceType"],
                    "State": instance["State"]["Name"],
                    "PublicIpAddress": instance.get("PublicIpAddress"),
                    "PrivateIpAddress": instance.get("PrivateIpAddress"),
                    "LaunchTime": instance["LaunchTime"],
                    "Tags": {tag["Key"]: tag["Value"] for tag in instance.get("Tags", [])}
                })
        return {"instances": instances, "count": len(instances)}
    
    elif name == "ec2_start_instance":
        ec2 = get_aws_client("ec2", region)
        response = ec2.start_instances(InstanceIds=[arguments["instance_id"]])
        return response["StartingInstances"]
    
    elif name == "ec2_stop_instance":
        ec2 = get_aws_client("ec2", region)
        response = ec2.stop_instances(InstanceIds=[arguments["instance_id"]])
        return response["StoppingInstances"]
    
    elif name == "ec2_describe_instance":
        ec2 = get_aws_client("ec2", region)
        response = ec2.describe_instances(InstanceIds=[arguments["instance_id"]])
        if response["Reservations"]:
            return response["Reservations"][0]["Instances"][0]
        return {"error": "Instance not found"}
    
    elif name == "ec2_list_security_groups":
        ec2 = get_aws_client("ec2", region)
        filters = []
        if arguments.get("vpc_id"):
            filters.append({"Name": "vpc-id", "Values": [arguments["vpc_id"]]})
        response = ec2.describe_security_groups(Filters=filters) if filters else ec2.describe_security_groups()
        return {"security_groups": response["SecurityGroups"], "count": len(response["SecurityGroups"])}
    
    elif name == "ec2_list_vpcs":
        ec2 = get_aws_client("ec2", region)
        response = ec2.describe_vpcs()
        return {"vpcs": response["Vpcs"], "count": len(response["Vpcs"])}
    
    elif name == "ec2_list_subnets":
        ec2 = get_aws_client("ec2", region)
        filters = []
        if arguments.get("vpc_id"):
            filters.append({"Name": "vpc-id", "Values": [arguments["vpc_id"]]})
        response = ec2.describe_subnets(Filters=filters) if filters else ec2.describe_subnets()
        return {"subnets": response["Subnets"], "count": len(response["Subnets"])}
    
    # S3 Tools
    elif name == "s3_list_buckets":
        s3 = get_aws_client("s3")
        response = s3.list_buckets()
        buckets = [{"Name": b["Name"], "CreationDate": b["CreationDate"]} for b in response["Buckets"]]
        return {"buckets": buckets, "count": len(buckets)}
    
    elif name == "s3_list_objects":
        s3 = get_aws_client("s3")
        params = {"Bucket": arguments["bucket"], "MaxKeys": arguments.get("max_keys", 100)}
        if arguments.get("prefix"):
            params["Prefix"] = arguments["prefix"]
        response = s3.list_objects_v2(**params)
        objects = response.get("Contents", [])
        return {"objects": objects, "count": len(objects), "truncated": response.get("IsTruncated", False)}
    
    elif name == "s3_get_bucket_info":
        s3 = get_aws_client("s3")
        bucket = arguments["bucket"]
        info = {"bucket": bucket}
        try:
            info["location"] = s3.get_bucket_location(Bucket=bucket)["LocationConstraint"] or "us-east-1"
        except: pass
        try:
            info["versioning"] = s3.get_bucket_versioning(Bucket=bucket)
        except: pass
        try:
            info["encryption"] = s3.get_bucket_encryption(Bucket=bucket)
        except: pass
        return info
    
    elif name == "s3_get_object_content":
        s3 = get_aws_client("s3")
        response = s3.get_object(Bucket=arguments["bucket"], Key=arguments["key"])
        content = response["Body"].read().decode("utf-8")
        return {"content": content, "content_type": response.get("ContentType"), "size": response.get("ContentLength")}
    
    # Lambda Tools
    elif name == "lambda_list_functions":
        lambda_client = get_aws_client("lambda", region)
        response = lambda_client.list_functions()
        functions = [{
            "FunctionName": f["FunctionName"],
            "Runtime": f.get("Runtime"),
            "Handler": f.get("Handler"),
            "CodeSize": f["CodeSize"],
            "MemorySize": f["MemorySize"],
            "Timeout": f["Timeout"],
            "LastModified": f["LastModified"]
        } for f in response["Functions"]]
        return {"functions": functions, "count": len(functions)}
    
    elif name == "lambda_get_function":
        lambda_client = get_aws_client("lambda", region)
        response = lambda_client.get_function(FunctionName=arguments["function_name"])
        return response
    
    elif name == "lambda_invoke":
        lambda_client = get_aws_client("lambda", region)
        payload = json.dumps(arguments.get("payload", {}))
        response = lambda_client.invoke(
            FunctionName=arguments["function_name"],
            InvocationType="RequestResponse",
            Payload=payload
        )
        result_payload = json.loads(response["Payload"].read().decode("utf-8"))
        return {"StatusCode": response["StatusCode"], "Payload": result_payload}
    
    # RDS Tools
    elif name == "rds_list_instances":
        rds = get_aws_client("rds", region)
        response = rds.describe_db_instances()
        instances = [{
            "DBInstanceIdentifier": i["DBInstanceIdentifier"],
            "DBInstanceClass": i["DBInstanceClass"],
            "Engine": i["Engine"],
            "EngineVersion": i["EngineVersion"],
            "DBInstanceStatus": i["DBInstanceStatus"],
            "Endpoint": i.get("Endpoint"),
            "AllocatedStorage": i["AllocatedStorage"]
        } for i in response["DBInstances"]]
        return {"instances": instances, "count": len(instances)}
    
    elif name == "rds_describe_instance":
        rds = get_aws_client("rds", region)
        response = rds.describe_db_instances(DBInstanceIdentifier=arguments["db_instance_identifier"])
        return response["DBInstances"][0] if response["DBInstances"] else {"error": "Instance not found"}
    
    elif name == "rds_list_clusters":
        rds = get_aws_client("rds", region)
        response = rds.describe_db_clusters()
        return {"clusters": response["DBClusters"], "count": len(response["DBClusters"])}
    
    # DynamoDB Tools
    elif name == "dynamodb_list_tables":
        dynamodb = get_aws_client("dynamodb", region)
        response = dynamodb.list_tables()
        return {"tables": response["TableNames"], "count": len(response["TableNames"])}
    
    elif name == "dynamodb_describe_table":
        dynamodb = get_aws_client("dynamodb", region)
        response = dynamodb.describe_table(TableName=arguments["table_name"])
        return response["Table"]
    
    elif name == "dynamodb_scan_table":
        dynamodb = get_aws_client("dynamodb", region)
        params = {"TableName": arguments["table_name"]}
        if arguments.get("limit"):
            params["Limit"] = arguments["limit"]
        response = dynamodb.scan(**params)
        return {"items": response["Items"], "count": response["Count"], "scanned_count": response["ScannedCount"]}
    
    # IAM Tools
    elif name == "iam_list_users":
        iam = get_aws_client("iam")
        response = iam.list_users()
        return {"users": response["Users"], "count": len(response["Users"])}
    
    elif name == "iam_list_roles":
        iam = get_aws_client("iam")
        response = iam.list_roles()
        return {"roles": response["Roles"], "count": len(response["Roles"])}
    
    elif name == "iam_list_policies":
        iam = get_aws_client("iam")
        scope = arguments.get("scope", "Local")
        response = iam.list_policies(Scope=scope)
        return {"policies": response["Policies"], "count": len(response["Policies"])}
    
    elif name == "iam_get_user":
        iam = get_aws_client("iam")
        response = iam.get_user(UserName=arguments["user_name"])
        return response["User"]
    
    elif name == "iam_get_role":
        iam = get_aws_client("iam")
        response = iam.get_role(RoleName=arguments["role_name"])
        return response["Role"]
    
    # CloudWatch Tools
    elif name == "cloudwatch_list_alarms":
        cw = get_aws_client("cloudwatch", region)
        params = {}
        if arguments.get("state"):
            params["StateValue"] = arguments["state"]
        response = cw.describe_alarms(**params)
        return {"alarms": response["MetricAlarms"], "count": len(response["MetricAlarms"])}
    
    elif name == "cloudwatch_get_metrics":
        cw = get_aws_client("cloudwatch", region)
        end_time = datetime.utcnow()
        start_time = end_time - timedelta(hours=arguments.get("hours", 1))
        response = cw.get_metric_statistics(
            Namespace=arguments["namespace"],
            MetricName=arguments["metric_name"],
            Dimensions=arguments["dimensions"],
            StartTime=start_time,
            EndTime=end_time,
            Period=arguments.get("period", 300),
            Statistics=["Average", "Maximum", "Minimum"]
        )
        return {"datapoints": response["Datapoints"], "label": response["Label"]}
    
    elif name == "cloudwatch_get_log_groups":
        logs = get_aws_client("logs", region)
        params = {}
        if arguments.get("prefix"):
            params["logGroupNamePrefix"] = arguments["prefix"]
        response = logs.describe_log_groups(**params)
        return {"log_groups": response["logGroups"], "count": len(response["logGroups"])}
    
    elif name == "cloudwatch_get_log_events":
        logs = get_aws_client("logs", region)
        response = logs.get_log_events(
            logGroupName=arguments["log_group_name"],
            logStreamName=arguments["log_stream_name"],
            limit=arguments.get("limit", 50)
        )
        return {"events": response["events"], "count": len(response["events"])}
    
    # ECS Tools
    elif name == "ecs_list_clusters":
        ecs = get_aws_client("ecs", region)
        response = ecs.list_clusters()
        return {"clusters": response["clusterArns"], "count": len(response["clusterArns"])}
    
    elif name == "ecs_list_services":
        ecs = get_aws_client("ecs", region)
        response = ecs.list_services(cluster=arguments["cluster"])
        return {"services": response["serviceArns"], "count": len(response["serviceArns"])}
    
    elif name == "ecs_list_tasks":
        ecs = get_aws_client("ecs", region)
        params = {"cluster": arguments["cluster"]}
        if arguments.get("service"):
            params["serviceName"] = arguments["service"]
        response = ecs.list_tasks(**params)
        return {"tasks": response["taskArns"], "count": len(response["taskArns"])}
    
    elif name == "ecs_describe_service":
        ecs = get_aws_client("ecs", region)
        response = ecs.describe_services(cluster=arguments["cluster"], services=[arguments["service"]])
        return response["services"][0] if response["services"] else {"error": "Service not found"}
    
    # EKS Tools
    elif name == "eks_list_clusters":
        eks = get_aws_client("eks", region)
        response = eks.list_clusters()
        return {"clusters": response["clusters"], "count": len(response["clusters"])}
    
    elif name == "eks_describe_cluster":
        eks = get_aws_client("eks", region)
        response = eks.describe_cluster(name=arguments["cluster_name"])
        return response["cluster"]
    
    # SNS Tools
    elif name == "sns_list_topics":
        sns = get_aws_client("sns", region)
        response = sns.list_topics()
        return {"topics": response["Topics"], "count": len(response["Topics"])}
    
    elif name == "sns_list_subscriptions":
        sns = get_aws_client("sns", region)
        if arguments.get("topic_arn"):
            response = sns.list_subscriptions_by_topic(TopicArn=arguments["topic_arn"])
        else:
            response = sns.list_subscriptions()
        return {"subscriptions": response["Subscriptions"], "count": len(response["Subscriptions"])}
    
    # SQS Tools
    elif name == "sqs_list_queues":
        sqs = get_aws_client("sqs", region)
        params = {}
        if arguments.get("prefix"):
            params["QueueNamePrefix"] = arguments["prefix"]
        response = sqs.list_queues(**params)
        return {"queues": response.get("QueueUrls", []), "count": len(response.get("QueueUrls", []))}
    
    elif name == "sqs_get_queue_attributes":
        sqs = get_aws_client("sqs", region)
        response = sqs.get_queue_attributes(QueueUrl=arguments["queue_url"], AttributeNames=["All"])
        return response["Attributes"]
    
    # Cost Explorer Tools
    elif name == "cost_get_cost_and_usage":
        ce = get_aws_client("ce", "us-east-1")  # Cost Explorer is only in us-east-1
        end_date = datetime.utcnow().date()
        start_date = end_date - timedelta(days=arguments.get("days", 30))
        params = {
            "TimePeriod": {"Start": str(start_date), "End": str(end_date)},
            "Granularity": arguments.get("granularity", "DAILY"),
            "Metrics": ["BlendedCost", "UnblendedCost", "UsageQuantity"]
        }
        if arguments.get("group_by"):
            params["GroupBy"] = [{"Type": "DIMENSION", "Key": arguments["group_by"]}]
        response = ce.get_cost_and_usage(**params)
        return {"results": response["ResultsByTime"]}
    
    elif name == "cost_get_forecast":
        ce = get_aws_client("ce", "us-east-1")
        start_date = datetime.utcnow().date()
        end_date = start_date + timedelta(days=arguments.get("days", 30))
        response = ce.get_cost_forecast(
            TimePeriod={"Start": str(start_date), "End": str(end_date)},
            Granularity=arguments.get("granularity", "MONTHLY"),
            Metric="BLENDED_COST"
        )
        return {"forecast": response}
    
    # Route53 Tools
    elif name == "route53_list_hosted_zones":
        route53 = get_aws_client("route53")
        response = route53.list_hosted_zones()
        return {"hosted_zones": response["HostedZones"], "count": len(response["HostedZones"])}
    
    elif name == "route53_list_records":
        route53 = get_aws_client("route53")
        response = route53.list_resource_record_sets(HostedZoneId=arguments["hosted_zone_id"])
        return {"records": response["ResourceRecordSets"], "count": len(response["ResourceRecordSets"])}
    
    # Secrets Manager Tools
    elif name == "secrets_list":
        sm = get_aws_client("secretsmanager", region)
        response = sm.list_secrets()
        return {"secrets": response["SecretList"], "count": len(response["SecretList"])}
    
    elif name == "secrets_get_value":
        sm = get_aws_client("secretsmanager", region)
        response = sm.get_secret_value(SecretId=arguments["secret_id"])
        return {"secret_string": response.get("SecretString"), "name": response["Name"], "arn": response["ARN"]}
    
    # SSM Parameter Store Tools
    elif name == "ssm_list_parameters":
        ssm = get_aws_client("ssm", region)
        params = {}
        if arguments.get("path"):
            params["ParameterFilters"] = [{"Key": "Path", "Values": [arguments["path"]]}]
        response = ssm.describe_parameters(**params)
        return {"parameters": response["Parameters"], "count": len(response["Parameters"])}
    
    elif name == "ssm_get_parameter":
        ssm = get_aws_client("ssm", region)
        response = ssm.get_parameter(
            Name=arguments["name"],
            WithDecryption=arguments.get("with_decryption", True)
        )
        return response["Parameter"]
    
    # CloudFormation Tools
    elif name == "cloudformation_list_stacks":
        cf = get_aws_client("cloudformation", region)
        params = {}
        if arguments.get("status_filter"):
            params["StackStatusFilter"] = arguments["status_filter"]
        response = cf.list_stacks(**params)
        return {"stacks": response["StackSummaries"], "count": len(response["StackSummaries"])}
    
    elif name == "cloudformation_describe_stack":
        cf = get_aws_client("cloudformation", region)
        response = cf.describe_stacks(StackName=arguments["stack_name"])
        return response["Stacks"][0] if response["Stacks"] else {"error": "Stack not found"}
    
    elif name == "cloudformation_list_stack_resources":
        cf = get_aws_client("cloudformation", region)
        response = cf.list_stack_resources(StackName=arguments["stack_name"])
        return {"resources": response["StackResourceSummaries"], "count": len(response["StackResourceSummaries"])}
    
    # ELB Tools
    elif name == "elb_list_load_balancers":
        elbv2 = get_aws_client("elbv2", region)
        response = elbv2.describe_load_balancers()
        return {"load_balancers": response["LoadBalancers"], "count": len(response["LoadBalancers"])}
    
    elif name == "elb_describe_target_groups":
        elbv2 = get_aws_client("elbv2", region)
        params = {}
        if arguments.get("load_balancer_arn"):
            params["LoadBalancerArn"] = arguments["load_balancer_arn"]
        response = elbv2.describe_target_groups(**params)
        return {"target_groups": response["TargetGroups"], "count": len(response["TargetGroups"])}
    
    # Auto Scaling Tools
    elif name == "autoscaling_list_groups":
        asg = get_aws_client("autoscaling", region)
        response = asg.describe_auto_scaling_groups()
        return {"groups": response["AutoScalingGroups"], "count": len(response["AutoScalingGroups"])}
    
    elif name == "autoscaling_describe_group":
        asg = get_aws_client("autoscaling", region)
        response = asg.describe_auto_scaling_groups(AutoScalingGroupNames=[arguments["group_name"]])
        return response["AutoScalingGroups"][0] if response["AutoScalingGroups"] else {"error": "Group not found"}
    
    # STS Tools
    elif name == "sts_get_caller_identity":
        sts = get_aws_client("sts")
        response = sts.get_caller_identity()
        return {"Account": response["Account"], "UserId": response["UserId"], "Arn": response["Arn"]}
    
    # General AWS Info
    elif name == "aws_get_regions":
        ec2 = get_aws_client("ec2", "us-east-1")
        response = ec2.describe_regions()
        return {"regions": [r["RegionName"] for r in response["Regions"]], "count": len(response["Regions"])}
    
    else:
        return {"error": f"Unknown tool: {name}"}


async def main():
    """Run the MCP server."""
    async with mcp.server.stdio.stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            InitializationOptions(
                server_name="aws-mcp-server",
                server_version="0.1.0",
                capabilities=server.get_capabilities(
                    notification_options=NotificationOptions(),
                    experimental_capabilities={},
                ),
            ),
        )


if __name__ == "__main__":
    asyncio.run(main())