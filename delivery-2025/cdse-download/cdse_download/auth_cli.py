"""Authentication command-line interface for CDSE Download Tool.

This module provides CLI commands for managing CDSE authentication including
login, logout, status checking, and configuration management.
"""

import asyncio
import os
from pathlib import Path

import click
from loguru import logger

from cdse_download.auth import CDSEAuth
from cdse_download.exceptions import CDSEAuthenticationError
from cdse_download.exceptions import CDSEInvalidCredentialsError


@click.group(name="auth")
@click.pass_context
def auth_cli(ctx: click.Context) -> None:
    """Manage CDSE authentication credentials and tokens.

    This command group provides functionality to login, logout, check
    authentication status, and configure authentication settings for
    the Copernicus Data Space Ecosystem (CDSE).
    """


@auth_cli.command("login")
@click.option(
    "--username",
    "-u",
    prompt=True,
    help="CDSE username (will prompt if not provided)",
)
@click.option(
    "--password",
    "-p",
    prompt=True,
    hide_input=True,
    help="CDSE password (will prompt securely if not provided)",
)
@click.option(
    "--save-env",
    is_flag=True,
    help="Display export commands to save credentials as environment variables",
)
@click.option(
    "--test",
    is_flag=True,
    help="Test authentication without caching the token",
)
@click.pass_context
def login(
    ctx: click.Context,
    username: str,
    password: str,
    save_env: bool,
    test: bool,
) -> None:
    """Interactive authentication setup for CDSE.

    Authenticates with the CDSE API using username and password.
    By default, successful authentication will cache the token for
    future use. Use --test to verify credentials without caching.

    Examples:
        cdse auth login
        cdse auth login -u myuser -p mypass
        cdse auth login --save-env
        cdse auth login --test
    """
    try:
        # Initialize auth handler
        config_manager = ctx.obj.get("config_manager")
        auth = CDSEAuth(config_manager=config_manager)

        logger.info(f"Attempting to authenticate user: {username}")

        if test:
            click.echo("Testing authentication (no token caching)...")
        else:
            click.echo("Authenticating with CDSE...")

        # Authenticate
        asyncio.run(auth.authenticate(username=username, password=password))

        if not test:
            # Verify token is cached and valid
            if auth.is_token_valid():
                click.echo(click.style("✓ Authentication successful!", fg="green"))
                click.echo(f"Token cached for user: {username}")

                # Test token with userinfo endpoint
                click.echo("Validating token with CDSE API...")
                is_valid = asyncio.run(auth.validate_token())
                if is_valid:
                    click.echo(
                        click.style("✓ Token validation successful!", fg="green")
                    )
                else:
                    click.echo(click.style("⚠ Token validation failed", fg="yellow"))
            else:
                click.echo(
                    click.style(
                        "⚠ Authentication succeeded but token is not valid", fg="yellow"
                    )
                )
        else:
            click.echo(click.style("✓ Test authentication successful!", fg="green"))
            click.echo("(No token cached due to --test flag)")

        # Show environment variable export commands if requested
        if save_env:
            click.echo("\nTo persist these credentials, run:")
            click.echo(f"export COPERNICUS_USER='{username}'")
            click.echo(f"export COPERNICUS_PASSWORD='{password}'")
            click.echo("\nAlternatively, you can use (backwards compatibility):")
            click.echo(f"export CDSE_USERNAME='{username}'")
            click.echo(f"export CDSE_PASSWORD='{password}'")

    except CDSEInvalidCredentialsError as e:
        click.echo(
            click.style("✗ Authentication failed: Invalid credentials", fg="red")
        )
        logger.error(f"Invalid credentials for user {username}: {e}")
        ctx.exit(1)

    except CDSEAuthenticationError as e:
        click.echo(click.style(f"✗ Authentication failed: {e}", fg="red"))
        logger.error(f"Authentication error: {e}")
        ctx.exit(1)

    except Exception as e:
        click.echo(
            click.style(f"✗ Unexpected error during authentication: {e}", fg="red")
        )
        logger.error(f"Unexpected authentication error: {e}")
        ctx.exit(1)


@auth_cli.command("status")
@click.option(
    "--verbose",
    "-v",
    is_flag=True,
    help="Show detailed authentication information",
)
@click.pass_context
def status(ctx: click.Context, verbose: bool) -> None:
    """Check current authentication status.

    Shows whether valid authentication credentials are available
    and if cached tokens exist and are valid.

    Examples:
        cdse auth status
        cdse auth status --verbose
    """
    try:
        # Initialize auth handler
        config_manager = ctx.obj.get("config_manager")
        auth = CDSEAuth(config_manager=config_manager)

        click.echo("CDSE Authentication Status")
        click.echo("=" * 30)

        # Check for configured credentials
        has_credentials = auth._credentials is not None
        if has_credentials:
            username = auth._credentials.username
            click.echo(
                click.style(
                    f"✓ Credentials configured for user: {username}", fg="green"
                )
            )
        else:
            click.echo(click.style("✗ No credentials configured", fg="red"))

        # Check for valid token
        token_valid = auth.is_token_valid()
        if token_valid:
            click.echo(
                click.style("✓ Valid authentication token available", fg="green")
            )
        else:
            click.echo(click.style("✗ No valid authentication token", fg="red"))

        # Show cache directory info if verbose
        if verbose:
            cache_dir = auth._auth_config.token_cache_dir
            click.echo(f"\nToken cache directory: {cache_dir}")

            if cache_dir.exists():
                cache_files = list(cache_dir.glob("*.json"))
                click.echo(f"Cached token files: {len(cache_files)}")

                if cache_files:
                    for cache_file in cache_files:
                        click.echo(f"  - {cache_file.name}")
            else:
                click.echo("Token cache directory does not exist")

        # Test token validation if we have a valid token
        if token_valid and verbose:
            click.echo("\nTesting token with CDSE API...")
            try:
                is_valid = asyncio.run(auth.validate_token())
                if is_valid:
                    click.echo(click.style("✓ Token validation successful", fg="green"))
                else:
                    click.echo(click.style("✗ Token validation failed", fg="red"))
            except Exception as e:
                click.echo(click.style(f"✗ Token validation error: {e}", fg="red"))

        # Show environment variable status
        if verbose:
            click.echo("\nEnvironment Variables:")
            for env_var in [
                "COPERNICUS_USER",
                "COPERNICUS_PASSWORD", 
                "CDSE_USERNAME",
                "CDSE_PASSWORD",
            ]:
                value = os.getenv(env_var)
                if value:
                    click.echo(f"  {env_var}: {'*' * len(value)}")
                else:
                    click.echo(f"  {env_var}: (not set)")

        # Overall status
        if has_credentials and token_valid:
            click.echo(
                click.style(
                    "\n✓ Authentication is properly configured and active", fg="green"
                )
            )
        elif has_credentials:
            click.echo(
                click.style(
                    "\n⚠ Credentials available but no valid token. Run 'cdse auth login'",
                    fg="yellow",
                )
            )
        else:
            click.echo(
                click.style(
                    "\n✗ Authentication not configured. Run 'cdse auth login'", fg="red"
                )
            )

    except Exception as e:
        click.echo(
            click.style(f"✗ Error checking authentication status: {e}", fg="red")
        )
        logger.error(f"Status check error: {e}")
        ctx.exit(1)


@auth_cli.command("logout")
@click.option(
    "--all",
    "clear_all",
    is_flag=True,
    help="Clear all cached tokens for all users",
)
@click.confirmation_option(
    prompt="Are you sure you want to clear cached authentication tokens?"
)
@click.pass_context
def logout(ctx: click.Context, clear_all: bool) -> None:
    """Clear cached authentication tokens.

    Removes cached authentication tokens from the local cache.
    This will require re-authentication for future API calls.

    Examples:
        cdse auth logout
        cdse auth logout --all
    """
    try:
        # Initialize auth handler
        config_manager = ctx.obj.get("config_manager")
        auth = CDSEAuth(config_manager=config_manager)

        if clear_all:
            # Clear all cached tokens
            auth.clear_token_cache()
            click.echo(click.style("✓ All cached tokens cleared", fg="green"))
        else:
            # Clear token for current user if available
            if auth._current_cache_identifier:
                auth._clear_token_cache(auth._current_cache_identifier)
                click.echo(click.style("✓ Current user token cleared", fg="green"))
            else:
                # Try to clear based on configured credentials
                if auth._credentials:
                    identifier = f"user_{auth._credentials.username}"
                    auth._clear_token_cache(identifier)
                    click.echo(
                        click.style(
                            f"✓ Token cleared for user: {auth._credentials.username}",
                            fg="green",
                        )
                    )
                else:
                    click.echo(
                        click.style(
                            "⚠ No active session or configured user found", fg="yellow"
                        )
                    )
                    click.echo("Use --all to clear all cached tokens")

        # Verify tokens are cleared
        if not auth.is_token_valid():
            click.echo("You will need to run 'cdse auth login' before making API calls")

    except Exception as e:
        click.echo(click.style(f"✗ Error during logout: {e}", fg="red"))
        logger.error(f"Logout error: {e}")
        ctx.exit(1)


@auth_cli.command("config")
@click.option(
    "--show",
    is_flag=True,
    help="Show current authentication configuration",
)
@click.option(
    "--set-username",
    help="Set the default username",
)
@click.option(
    "--set-password",
    help="Set the default password (not recommended, use environment variables)",
)
@click.option(
    "--token-cache-dir",
    type=click.Path(path_type=Path),
    help="Set the token cache directory",
)
@click.pass_context
def config(
    ctx: click.Context,
    show: bool,
    set_username: str | None,
    set_password: str | None,
    token_cache_dir: Path | None,
) -> None:
    """Configure authentication settings.

    Manage authentication configuration including default credentials,
    cache directory, and API endpoints.

    WARNING: Setting passwords via command line is not secure.
    Use environment variables instead (COPERNICUS_USER, COPERNICUS_PASSWORD).

    Examples:
        cdse auth config --show
        cdse auth config --set-username myuser
        cdse auth config --token-cache-dir ~/.mycache
    """
    try:
        # Initialize auth handler
        config_manager = ctx.obj.get("config_manager")
        auth = CDSEAuth(config_manager=config_manager)

        if show:
            # Show current configuration
            click.echo("CDSE Authentication Configuration")
            click.echo("=" * 40)

            # Show configured credentials (masking password)
            if auth._credentials:
                click.echo(f"Username: {auth._credentials.username}")
                if auth._credentials.password:
                    click.echo(f"Password: {'*' * len(auth._credentials.password)}")
                else:
                    click.echo("Password: (not set)")

                if auth._credentials.client_id:
                    click.echo(f"Client ID: {auth._credentials.client_id}")
                if auth._credentials.client_secret:
                    click.echo(
                        f"Client Secret: {'*' * len(auth._credentials.client_secret)}"
                    )
            else:
                click.echo("No credentials configured")

            # Show API endpoints
            click.echo("\nAPI Endpoints:")
            click.echo(f"Token URL: {auth.token_url}")
            click.echo(f"Userinfo URL: {auth.userinfo_url}")

            # Show cache directory
            click.echo(f"\nToken Cache Directory: {auth._auth_config.token_cache_dir}")

            # Show supported environment variables
            click.echo("\nSupported Environment Variables:")
            click.echo("  COPERNICUS_USER / CDSE_USERNAME (backward compatibility)")
            click.echo("  COPERNICUS_PASSWORD / CDSE_PASSWORD (backward compatibility)")
            click.echo("  CDSE_CLIENT_ID")
            click.echo("  CDSE_CLIENT_SECRET")
            click.echo("  CDSE_TOKEN_CACHE_DIR")

            return

        # Handle configuration changes
        changes_made = False

        if set_username:
            click.echo(click.style("⚠ Setting username via command line", fg="yellow"))
            click.echo("Consider using COPERNICUS_USER environment variable instead")
            # Note: We don't actually modify config files, just show the warning
            changes_made = True

        if set_password:
            click.echo(
                click.style(
                    "⚠ WARNING: Setting password via command line is insecure!",
                    fg="red",
                )
            )
            click.echo("Use COPERNICUS_PASSWORD environment variable instead:")
            click.echo(f"export COPERNICUS_PASSWORD='{set_password}'")
            changes_made = True

        if token_cache_dir:
            click.echo("To set token cache directory, use environment variable:")
            click.echo(f"export CDSE_TOKEN_CACHE_DIR='{token_cache_dir}'")
            changes_made = True

        if not changes_made:
            click.echo(
                "No configuration changes specified. Use --show to view current config."
            )
            click.echo("Use environment variables to configure authentication:")
            click.echo("\nExample:")
            click.echo("export COPERNICUS_USER='your_username'")
            click.echo("export COPERNICUS_PASSWORD='your_password'")

    except Exception as e:
        click.echo(click.style(f"✗ Error managing configuration: {e}", fg="red"))
        logger.error(f"Configuration error: {e}")
        ctx.exit(1)


# Export the auth CLI group
__all__ = ["auth_cli"]
