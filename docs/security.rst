Security
========

Report vulnerabilities privately to security@aqwel.ai. Include the
affected version, platform, impact and a minimal example with credentials
and private data removed.

Threat Model
------------

OpenKL runs native code with the Python process's permissions. The terminal
worker executes local code with the user's permissions. Native POSIX
shared-memory objects are created with mode ``0600``. Keep Flight SQL on
the default loopback address unless the deployment provides suitable
authentication and transport protection.

Homomorphic encryption
----------------------

The homomorphic-encryption modules are research-grade and have had no
independent security audit.
