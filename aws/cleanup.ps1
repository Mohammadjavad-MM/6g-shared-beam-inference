# Windows PowerShell. Deletes only what launch.ps1 created (tag Project=beam-sim).
param([string]$Profile = "beam-research")
$env:AWS_PROFILE = $Profile
$env:AWS_REGION = "us-east-2"
$env:AWS_PAGER = ""
$mine = "Name=tag:Project,Values=beam-sim"
$ids = aws ec2 describe-instances --filters $mine "Name=instance-state-name,Values=pending,running,stopping,stopped" --query "Reservations[].Instances[].InstanceId" --output text
if ($ids) {
    $ids = $ids -split "\s+"
    aws ec2 terminate-instances --instance-ids $ids --query "TerminatingInstances[].[InstanceId,CurrentState.Name]" --output text
    aws ec2 wait instance-terminated --instance-ids $ids
}
aws ec2 delete-security-group --group-name "beam-sim"
Write-Host "Machines and disks that are left (both lists should be empty):"
aws ec2 describe-instances --filters $mine "Name=instance-state-name,Values=pending,running,stopping,stopped" --query "Reservations[].Instances[].InstanceId"
aws ec2 describe-volumes --filters $mine --query "Volumes[].VolumeId"
