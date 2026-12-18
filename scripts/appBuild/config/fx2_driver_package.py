"""The Lumascope Classic driver package (LS460, LS560, LS620, LS720).

The signed pair, ``Lumascope_Classic.inf`` and its catalog
``Lumascope_Classic.cat``, is committed in
``scripts/appBuild/build_exe/fx2_driver/``, and every build carries it as
committed, after ``driver_package.check_driver_package`` finds the INF is
the one its catalog was signed over. The catalog holds the INF's SHA-256,
so an INF edited, its comments or its line endings included, and not
signed again is refused on any platform, at its own commit. The signer's
chain and timestamp are checked once, by the signing run's ``signtool
verify``, since nothing off Windows can read them and nothing after that
run changes them.

This module is the signing's: ``write_driver_ver``, when ``build.ps1
-SignClassicDriver`` signs a new pair in the build's own clone, makes the
INF's ``DriverVer`` the signing day's date and the driver's own version,
the committed one with its last part raised by one, since the driver step
finds our current package by its ``DriverVer``. The version is the
driver's, not the app's: a signing waits on no app version.

Run by ``build.ps1``::

    python fx2_driver_package.py sign <the clone's inf>

It prints the ``DriverVer`` written.
"""

from __future__ import annotations

import datetime
import importlib.util
import os
import sys

INF_NAME = 'Lumascope_Classic.inf'


def _load_driver_package():
    # build.ps1 runs this file by path, and the suite loads it by path, so its
    # sibling is loaded the same way.
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'driver_package.py')
    spec = importlib.util.spec_from_file_location('driver_package', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


driver_package = _load_driver_package()


def write_driver_ver(inf_path: str, sign_date: datetime.date) -> str:
    """Write the INF's ``DriverVer`` in place, for the catalog signed over it.

    Only the value changes: the catalog is made from the INF's bytes as
    committed. The driver step keeps the package with our current
    ``DriverVer`` and deletes our others, so each signing writes a version
    no signing wrote before: the committed one with its last part raised
    by one.

    Args:
        inf_path: The INF in the build's clone.
        sign_date: The signing day (UTC).

    Returns:
        The ``DriverVer`` written, date then version.

    Raises:
        SystemExit: The committed ``DriverVer`` is not one real date and
            four-part version.
    """
    with open(inf_path, 'rb') as f:
        text = f.read().decode('ascii')
    _, version = driver_package.driver_ver(inf_path, text)
    *head, last = version.split('.')
    written = f'{sign_date:%m/%d/%Y},{".".join([*head, str(int(last) + 1)])}'
    text = driver_package.DRIVER_VER_LINE.sub(lambda m: m.group(1) + written, text, count=1)
    with open(inf_path, 'wb') as f:
        f.write(text.encode('ascii'))
    return written


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == 'sign':
        print(write_driver_ver(sys.argv[2], datetime.datetime.now(datetime.UTC).date()))
    else:
        raise SystemExit("usage: fx2_driver_package.py sign <the clone's inf>")
