# The CodeGraph image plus the repository it answers questions about.
ARG BASE
FROM ${BASE}
ARG REPO_DIR=examples/sample-shop
COPY ${REPO_DIR} /repo
