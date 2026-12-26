"""Deny new use of disqualified CPU implementations. Retain all historical records."""

from .common import require, sha

# The direct-physics build and three ablations using the same object.
RETIRED = {
    "release": "68f8b4f3f9edad9c7c10226b0ab25bea1f378745a89f9a717393a3cda9ebb1f7",
    "check": "005727f82995e2a6c5c188e89f5ae61da51d593d691772aa39919535f39d66d5",
    "dense": "893d9beef371fd5b59d5a00fb88cd4419561c6a4fe2ace5a38a3ead891938901",
    "dense_check": "25bda2bd039ef61d60c0f7a625a1668b69f82af568d38860b75f2b67701e8c45",
    "generic": "996399e9c35c57af73cc63fe12ed9f388771cf5819ea5563497b5bb8f7032f22",
    "generic_check": "d2b66593f31ab372a4e2433ee84ff6c9b0fc256485c8ed0833730577da4e31d1",
    "both": "a045bc88644a3c9c012bc943e332d41753a5e9aee12877ca891faa0d89a401cc",
    "both_check": "d4964d719296031fdaa2f4246cf1586319c8683c4b8bd17b808bfe693cb38b4a",
}


def admissible(*paths):
    for path in paths:
        require(
            sha(path) not in RETIRED.values(),
            "disqualified physics implementation, rebuild from frozen objects",
        )
