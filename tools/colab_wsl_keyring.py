"""Python keyring adapter for the Colab CLI in headless Ubuntu WSL."""

import base64
import hashlib
import os
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

from keyring.backend import KeyringBackend
from keyring.errors import PasswordDeleteError


def _dpapi(operation, data):
    # Pass data only over pipes, never on the command line or in environment variables.
    command = r"""
    $ErrorActionPreference = 'Stop'
    Add-Type -AssemblyName System.Security
    $bytes = [Convert]::FromBase64String([Console]::In.ReadToEnd())
    $result = [Security.Cryptography.ProtectedData]::OPERATION(
        $bytes, $null, [Security.Cryptography.DataProtectionScope]::CurrentUser)
    [Console]::Out.Write([Convert]::ToBase64String($result))
    """.replace("OPERATION", operation)
    result = subprocess.run(
        ["/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe",
         "-NoProfile", "-NonInteractive", "-Command", command],
        input=base64.b64encode(data), capture_output=True, check=True, timeout=10,
    )
    return base64.b64decode(result.stdout.strip(), validate=True)


class WindowsKeyring(KeyringBackend):
    """Store only Windows-user-encrypted blobs in the WSL user's home directory."""

    priority = 1

    @staticmethod
    def _path(service, username):
        name = hashlib.sha256(f"{service}\0{username}".encode()).hexdigest()
        return Path.home() / ".local/share/telecom-colab/keyring" / name

    def get_password(self, service, username):
        try:
            encrypted = self._path(service, username).read_bytes()
        except FileNotFoundError:
            return None
        return _dpapi("Unprotect", encrypted).decode()

    def set_password(self, service, username, password):
        encrypted = _dpapi("Protect", password.encode())
        path = self._path(service, username)
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            tmp.write(encrypted)
        os.replace(tmp.name, path)

    def delete_password(self, service, username):
        try:
            self._path(service, username).unlink()
        except FileNotFoundError as exc:
            raise PasswordDeleteError("No saved Colab login") from exc
