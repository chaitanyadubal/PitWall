#!/bin/bash
# ─────────────────────────────────────────────────────────────────
#  PitWall Predictor — Full Deploy Script
#  Usage: ./scripts/deploy.sh your@email.com us-east-1
# ─────────────────────────────────────────────────────────────────
set -e

EMAIL="${1:-your@email.com}"
REGION="${2:-us-east-1}"
PROJECT="pitwall-predictor"

echo ""
echo "=================================================="
echo "  PitWall Predictor — AWS Deploy"
echo "  Email: $EMAIL | Region: $REGION"
echo "=================================================="
echo ""

# Step 1: Check model exists
if [ ! -f "training/pit_model.pkl" ]; then
    echo "ERROR: training/pit_model.pkl not found."
    echo "Run this first:  python training/train_model.py"
    exit 1
fi
echo "✅ Model found"

# Step 2: Deploy CloudFormation
echo ""
echo "📦 Deploying CloudFormation stack..."
aws cloudformation deploy \
    --template-file cloudformation/stack.yaml \
    --stack-name "$PROJECT" \
    --parameter-overrides \
        ProjectName="$PROJECT" \
        AlertEmail="$EMAIL" \
    --capabilities CAPABILITY_NAMED_IAM \
    --region "$REGION" \
    --no-fail-on-empty-changeset
echo "✅ Stack deployed"

# Step 3: Get resource names from stack outputs
MODEL_BUCKET=$(aws cloudformation describe-stacks \
    --stack-name "$PROJECT" \
    --region "$REGION" \
    --query "Stacks[0].Outputs[?OutputKey=='ModelBucketName'].OutputValue" \
    --output text)

FRONTEND_BUCKET=$(aws cloudformation describe-stacks \
    --stack-name "$PROJECT" \
    --region "$REGION" \
    --query "Stacks[0].Outputs[?OutputKey=='FrontendBucketName'].OutputValue" \
    --output text)

API_ENDPOINT=$(aws cloudformation describe-stacks \
    --stack-name "$PROJECT" \
    --region "$REGION" \
    --query "Stacks[0].Outputs[?OutputKey=='APIEndpoint'].OutputValue" \
    --output text)

CLOUDFRONT_URL=$(aws cloudformation describe-stacks \
    --stack-name "$PROJECT" \
    --region "$REGION" \
    --query "Stacks[0].Outputs[?OutputKey=='CloudFrontURL'].OutputValue" \
    --output text)

echo "  Model bucket:    $MODEL_BUCKET"
echo "  Frontend bucket: $FRONTEND_BUCKET"
echo "  API endpoint:    $API_ENDPOINT"

# Step 4: Upload ML model files to S3
echo ""
echo "📤 Uploading ML model to S3..."
aws s3 cp training/pit_model.pkl   s3://$MODEL_BUCKET/pit_model.pkl   --region "$REGION"
aws s3 cp training/scaler.pkl      s3://$MODEL_BUCKET/scaler.pkl      --region "$REGION"
aws s3 cp training/model_info.json s3://$MODEL_BUCKET/model_info.json --region "$REGION"
echo "✅ Model uploaded"

# Step 5: Package and deploy Lambda
echo ""
echo "📦 Packaging Lambda function..."
cd lambda
pip install xgboost scikit-learn numpy -t ./packages/ --quiet 2>/dev/null || true
cp handler.py packages/
cd packages
zip -r9 ../..//tmp/lambda.zip . --quiet
cd ../..

echo "📤 Deploying Lambda code..."
aws lambda update-function-code \
    --function-name "${PROJECT}-predictor" \
    --zip-file fileb:///tmp/lambda.zip \
    --region "$REGION" > /dev/null
echo "✅ Lambda deployed"

# Step 6: Inject API URL into frontend and upload
echo ""
echo "📤 Building and uploading frontend..."
sed "s|YOUR_API_ENDPOINT|$API_ENDPOINT|g" frontend/index.html > /tmp/index.html
aws s3 cp /tmp/index.html s3://$FRONTEND_BUCKET/index.html \
    --content-type text/html --region "$REGION"
echo "✅ Frontend uploaded"

# Step 7: Confirm SNS subscription email
echo ""
echo "=================================================="
echo "✅ DEPLOYMENT COMPLETE"
echo "=================================================="
echo ""
echo "🌐 Dashboard URL: $CLOUDFRONT_URL"
echo "🔌 API Endpoint:  $API_ENDPOINT"
echo ""
echo "📋 NEXT STEPS:"
echo ""
echo "1. Check your email ($EMAIL) and confirm the SNS subscription"
echo ""
echo "2. Test predictions manually:"
echo "   curl $API_ENDPOINT/trigger/SESSION_KEY"
echo "   (get session key from: $API_ENDPOINT/sessions)"
echo ""
echo "3. On race weekend — enable live predictions:"
echo "   aws events enable-rule --name ${PROJECT}-schedule --region $REGION"
echo ""
echo "4. After race — disable to save Lambda invocations:"
echo "   aws events disable-rule --name ${PROJECT}-schedule --region $REGION"
echo ""
echo "5. CloudFront takes 2-3 min to propagate. Then visit:"
echo "   $CLOUDFRONT_URL"
echo ""
