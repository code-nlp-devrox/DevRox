import json
import os
import subprocess
import logging

# Configure logging
logger = logging.getLogger()
logger.setLevel(logging.INFO)

def lambda_handler(event, context):
    """
    Lambda function to test if the Node.js layer is properly configured
    """
    logger.info("Testing Node.js Lambda layer")
    
    # Check expected paths for Node.js in the Lambda layer
    paths_to_check = [
        '/opt/bin/node',
        '/opt/node_modules/typescript'
    ]
    
    results = {}
    
    # Check directory structure
    if os.path.exists('/opt'):
        results['opt_exists'] = True
        opt_contents = os.listdir('/opt')
        results['opt_contents'] = opt_contents
        logger.info(f"Contents of /opt: {opt_contents}")
    else:
        results['opt_exists'] = False
        logger.error("The /opt directory does not exist")
    
    # Check bin directory
    if os.path.exists('/opt/bin'):
        results['bin_exists'] = True
        bin_contents = os.listdir('/opt/bin')
        results['bin_contents'] = bin_contents
        logger.info(f"Contents of /opt/bin: {bin_contents}")
    else:
        results['bin_exists'] = False
        logger.error("The /opt/bin directory does not exist")
    
    # Check if Node.js exists and is executable
    node_path = '/opt/bin/node'
    if os.path.exists(node_path):
        results['node_exists'] = True
        
        # Check permissions
        import stat
        st = os.stat(node_path)
        is_executable = bool(st.st_mode & stat.S_IXUSR)
        permissions = oct(st.st_mode)
        results['node_permissions'] = permissions
        results['node_executable'] = is_executable
        
        logger.info(f"Node.js binary exists at {node_path}")
        logger.info(f"Permissions: {permissions}, Executable: {is_executable}")
        
        # Try to execute Node.js
        try:
            process = subprocess.run([node_path, '--version'], capture_output=True, text=True, check=True)
            version = process.stdout.strip()
            results['node_version'] = version
            results['node_runnable'] = True
            logger.info(f"Successfully ran Node.js, version: {version}")
        except Exception as e:
            results['node_runnable'] = False
            results['node_error'] = str(e)
            logger.error(f"Failed to run Node.js: {e}")
    else:
        results['node_exists'] = False
        logger.error(f"Node.js binary not found at {node_path}")
    
    # Check TypeScript installation
    ts_path = '/opt/node_modules/typescript'
    if os.path.exists(ts_path):
        results['typescript_exists'] = True
        
        # List contents
        ts_contents = os.listdir(ts_path)
        results['typescript_contents'] = ts_contents[:5]  # First 5 items
        
        logger.info(f"TypeScript directory exists with {len(ts_contents)} files")
        
        # Try to run a simple TypeScript check using Node.js
        if results.get('node_runnable', False):
            try:
                # Create a simple test file
                test_file = '/tmp/test.js'
                with open(test_file, 'w') as f:
                    f.write('console.log("TypeScript path: " + require.resolve("typescript"));')
                
                # Run it
                process = subprocess.run([node_path, test_file], capture_output=True, text=True, check=True)
                ts_output = process.stdout.strip()
                results['typescript_output'] = ts_output
                results['typescript_runnable'] = True
                logger.info(f"TypeScript check output: {ts_output}")
            except Exception as e:
                results['typescript_runnable'] = False
                results['typescript_error'] = str(e)
                logger.error(f"Failed to run TypeScript check: {e}")
    else:
        results['typescript_exists'] = False
        logger.error(f"TypeScript not found at {ts_path}")
    
    # Try to find node anywhere
    try:
        find_cmd = "find /opt -name node -type f 2>/dev/null || true"
        process = subprocess.run(find_cmd, shell=True, capture_output=True, text=True, check=False)
        if process.stdout.strip():
            alt_paths = process.stdout.strip().split('\n')
            results['alternative_node_paths'] = alt_paths
            logger.info(f"Alternative Node.js paths found: {alt_paths}")
    except Exception as e:
        logger.error(f"Error searching for Node.js: {e}")
    
    return {
        'statusCode': 200,
        'body': json.dumps({
            'message': 'Node.js Lambda layer test completed',
            'results': results
        })
    } 