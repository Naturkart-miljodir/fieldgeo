"""CLI utility functions to avoid circular imports."""

import click
from cdse_download.auth import CDSEAuth


def get_auth_from_context(ctx: click.Context) -> CDSEAuth:
    """Get CDSEAuth instance with CLI credentials from Click context.

    Args:
        ctx: Click context containing CLI options

    Returns:
        CDSEAuth instance with CLI credentials applied
    """
    return CDSEAuth(
        cli_username=ctx.obj.get("username"),
        cli_password=ctx.obj.get("password"),
    )