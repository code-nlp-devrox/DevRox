import json
import os
import subprocess
import logging
from pathlib import Path

# Configure logging
logger = logging.getLogger()
logger.setLevel(logging.INFO)

def lambda_handler(event, context):
    """
    Lambda function that tests if TypeScript is properly installed in the Lambda layer.
    """
    logger.info("Testing Lambda layer TypeScript installation")
    
    # Check if the TypeScript module exists
    typescript_path = "/opt/node_modules/typescript"
    node_bin_path = "/opt/bin/node"
    
    # Prepare result
    result = {
        "success": False,
        "typescript_exists": os.path.exists(typescript_path),
        "node_exists": os.path.exists(node_bin_path),
        "details": {},
        "execution_result": None
    }
    
    # Log environment details
    logger.info(f"Node.js binary exists: {result['node_exists']}")
    logger.info(f"TypeScript module exists: {result['typescript_exists']}")
    
    # List the installed binaries
    if os.path.exists("/opt/bin"):
        bin_files = os.listdir("/opt/bin")
        result["details"]["bin_files"] = bin_files
        logger.info(f"Files in /opt/bin: {bin_files}")
    else:
        logger.warning("Directory /opt/bin does not exist")
        result["details"]["bin_error"] = "Directory /opt/bin does not exist"
    
    # List TypeScript files if they exist
    if result["typescript_exists"]:
        ts_files = os.listdir(typescript_path)
        result["details"]["typescript_files"] = ts_files[:10]  # First 10 files
        logger.info(f"TypeScript directory contains {len(ts_files)} files")
    
    # Create test script in /tmp
    test_script_path = "/tmp/test_typescript.js"
    
    test_script = """
    try {
        // Load TypeScript
        const ts = require('/opt/node_modules/typescript');
        console.log('TypeScript version:', ts.version);
        
        // Test TypeScript functionality
        const sourceText = 'const x: number = 5;';
        const sourceFile = ts.createSourceFile(
            'test.ts',
            sourceText,
            ts.ScriptTarget.Latest,
            true
        );
        
        // Success
        console.log('TypeScript test successful!');
        process.exit(0);
    } catch (error) {
        console.error('TypeScript test failed:', error.message);
        process.exit(1);
    }
    """
    
    with open(test_script_path, "w") as f:
        f.write(test_script)
    
    # Run the test script using Node.js from the layer
    try:
        if result["node_exists"] and result["typescript_exists"]:
            logger.info("Running TypeScript test script...")
            
            # Execute the Node.js script
            process = subprocess.run(
                [node_bin_path, test_script_path],
                capture_output=True,
                text=True,
                check=False
            )
            
            # Capture output
            result["execution_result"] = {
                "returncode": process.returncode,
                "stdout": process.stdout,
                "stderr": process.stderr
            }
            
            # Check if successful
            result["success"] = process.returncode == 0
            
            if result["success"]:
                logger.info("TypeScript test successful!")
                logger.info(f"Output: {process.stdout}")
            else:
                logger.error("TypeScript test failed!")
                logger.error(f"Error: {process.stderr}")
        else:
            logger.error("Cannot run test: Missing Node.js or TypeScript")
    except Exception as e:
        logger.error(f"Error executing test script: {str(e)}")
        result["execution_result"] = {
            "error": str(e)
        }
    
    return {
        "statusCode": 200 if result["success"] else 500,
        "body": json.dumps(result)
    } 