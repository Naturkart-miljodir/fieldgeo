# CDSE Authentication Guide

## Overview

The Copernicus Data Space Ecosystem (CDSE) requires authentication to access
data and APIs. This library supports multiple authentication methods and
credential sources.

## Required Credentials

To use CDSE APIs, you need:

1. **Username and Password**: Obtained by registering at
   [dataspace.copernicus.eu](https://dataspace.copernicus.eu)
2. **Optional**: OAuth2 client credentials for advanced use cases

### Registration Process

1. Visit [https://dataspace.copernicus.eu](https://dataspace.copernicus.eu)
2. Click the avatar logo in the top right corner
3. Click "REGISTER" to create an account
4. Verify your email address
5. Use your registered username/password for API access

## Supported Environment Variables

The library supports multiple environment variable names for compatibility:

### Primary Variables (Recommended)

```bash
export CDSE_USERNAME="your_username"
export CDSE_PASSWORD="your_password"
```

### Alternative Variables (For Compatibility)

```bash
export COPERNICUS_USER="your_username"
export COPERNICUS_PASSWORD="your_password"
```

### Advanced Configuration

```bash
export CDSE_CLIENT_ID="your_client_id"           # Optional OAuth2 client
export CDSE_CLIENT_SECRET="your_client_secret"   # Optional OAuth2 secret
export CDSE_TOKEN_CACHE_DIR="~/.cdse/tokens"     # Custom token cache location
```

## Configuration Priority

The authentication system loads credentials in this priority order:

1. **Command-line arguments** (highest priority)
2. **Configuration file** (if specified)
3. **Environment variables** (`CDSE_*` takes priority over `COPERNICUS_*`)
4. **User config file** (`~/.cdse/config.yml`)
5. **System config file** (`/etc/cdse/config.yml`)
6. **`.netrc` file** (lowest priority)

## Usage Examples

### Using Environment Variables

```python
import os
from cdse_download.auth import CDSEAuth

# Set environment variables
os.environ['CDSE_USERNAME'] = 'your_username'
os.environ['CDSE_PASSWORD'] = 'your_password'

# Initialize authentication
auth = CDSEAuth()

# Authenticate (uses environment variables)
token = auth.authenticate_sync()
print(f"Access token: {token}")
```

### Using Configuration File

```python
from cdse_download.auth import CDSEAuth
from pathlib import Path

# Create config file
config_content = """
auth:
  username: your_username
  password: your_password
"""

config_path = Path("config.yml")
config_path.write_text(config_content)

# Initialize with config file
auth = CDSEAuth(config_path=config_path)
token = auth.authenticate_sync()
```

### Using .netrc File

```bash
# Add to ~/.netrc
echo "machine dataspace.copernicus.eu login your_username password your_password" >> ~/.netrc
chmod 600 ~/.netrc
```

```python
from cdse_download.auth import CDSEAuth

# Will automatically use .netrc
auth = CDSEAuth()
token = auth.authenticate_sync()
```

## Security Best Practices

1. **Never hardcode credentials** in your application code
2. **Use environment variables** or configuration files
3. **Set proper file permissions** (0600) for config files
4. **Use token caching** to minimize authentication requests
5. **Consider using OAuth2 client credentials** for production applications

## Authentication Endpoints

- **Token endpoint**:
  `https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token`
- **User info endpoint**:
  `https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/userinfo`

## Troubleshooting

### Common Issues

1. **Invalid credentials**: Verify your username/password are correct
2. **Network issues**: Check internet connection and firewall settings
3. **Token expired**: The library automatically handles token refresh
4. **Cache issues**: Clear token cache with `auth.clear_token_cache()`

### Debug Authentication

```python
import logging
from cdse_download.auth import CDSEAuth

# Enable debug logging
logging.basicConfig(level=logging.DEBUG)

auth = CDSEAuth()
try:
    token = auth.authenticate_sync()
    print("Authentication successful!")
except Exception as e:
    print(f"Authentication failed: {e}")
```

## API Rate Limits

- CDSE implements rate limiting for API requests
- The library automatically handles rate limit responses
- Tokens are cached to minimize authentication requests
- Use appropriate delays between requests for bulk operations

For more information, visit the
[CDSE Documentation](https://documentation.dataspace.copernicus.eu/).
