# Windows PowerShell. Starts two m7i-flex.large machines in one private network.
# Stops at once if the AWS account is not on the Free plan.
param([string]$Profile = "beam-research", [string]$KeyFolder = "$env:USERPROFILE\.ssh")
$ErrorActionPreference = "Stop"
$env:AWS_PROFILE = $Profile
$env:AWS_REGION = "us-east-2"
$env:AWS_PAGER = ""
function Check { if ($LASTEXITCODE -ne 0) { throw "The last AWS command failed." } }

$plan = aws freetier get-account-plan-state --region us-east-1 --output json | ConvertFrom-Json; Check
if ($plan.accountPlanType -ne "FREE") { throw "Account plan is $($plan.accountPlanType), not FREE. Nothing was started." }
Write-Host "Free plan confirmed. Credit left:" $plan.accountPlanRemainingCredits.amount

$type = "m7i-flex.large"
$eligible = aws ec2 describe-instance-types --instance-types $type --query "InstanceTypes[0].FreeTierEligible" --output text; Check
if ($eligible -ne "True") { throw "$type is not on the Free plan list. Nothing was started." }

# A temporary SSH key, kept outside the project folder
$key = Join-Path $KeyFolder "beam-sim"
if (-not (Test-Path $key)) { ssh-keygen -q -t ed25519 -f $key -N '""' }
$boot = (Get-Content "$PSScriptRoot\first_boot.sh" -Raw).Replace("__PUBLIC_KEY__", (Get-Content "$key.pub" -Raw).Trim()).Replace("`r`n", "`n")
$bootFile = Join-Path $env:TEMP "beam-first-boot.sh"
[IO.File]::WriteAllText($bootFile, $boot)

$image = aws ssm get-parameter --name "/aws/service/canonical/ubuntu/server/24.04/stable/current/amd64/hvm/ebs-gp3/ami-id" --query "Parameter.Value" --output text; Check
$vpc = aws ec2 describe-vpcs --filters "Name=is-default,Values=true" --query "Vpcs[0].VpcId" --output text; Check

# Firewall: SSH only from this computer, ports 5001-5002 only between the two machines
$myAddress = (Invoke-RestMethod "https://checkip.amazonaws.com").Trim()
$group = aws ec2 create-security-group --group-name "beam-sim" --description "Beam simulation, temporary" --vpc-id $vpc --query GroupId --output text; Check
aws ec2 authorize-security-group-ingress --group-id $group --protocol tcp --port 22 --cidr "$myAddress/32" | Out-Null; Check
aws ec2 authorize-security-group-ingress --group-id $group --protocol tcp --port "5001-5002" --source-group $group | Out-Null; Check

$disk = "DeviceName=/dev/sda1,Ebs={VolumeSize=16,VolumeType=gp3,DeleteOnTermination=true,Encrypted=true}"
$ids = aws ec2 run-instances --count 2 --image-id $image --instance-type $type --security-group-ids $group `
    --associate-public-ip-address --instance-initiated-shutdown-behavior terminate `
    --metadata-options "HttpTokens=required" --block-device-mappings $disk --user-data "file://$bootFile" `
    --tag-specifications "ResourceType=instance,Tags=[{Key=Project,Value=beam-sim}]" "ResourceType=volume,Tags=[{Key=Project,Value=beam-sim}]" `
    --query "Instances[].InstanceId" --output text; Check
$ids = $ids -split "\s+"
aws ec2 wait instance-status-ok --instance-ids $ids; Check
aws ec2 describe-instances --instance-ids $ids --query "Reservations[].Instances[].[InstanceId,PublicIpAddress,PrivateIpAddress,LaunchTime]" --output table
