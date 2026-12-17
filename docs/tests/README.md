# Actual historical application test reports

These are existing execution logs, not newly invented test summaries. Model/provider calls in the application test suite are mocked where the test source specifies; passing these tests is not evidence of live specialist inference or successful deployment.

| Evidence | Observed result | Qualification |
|---|---|---|
| [Earlier regression run](pytest_earlier_regression_failures.log) | 3 failed, 13 passed, 1 warning | Preserved negative result preceding later passing runs. |
| [Later full recorded run](pytest_17_passed.log) | 17 passed, 1 warning, 32.27 seconds | Same log then records missing `alembic.exe` errors; pytest success does not imply migration success. |
| [Subsequent database-unavailable attempt](later_database_unavailable_excerpt.log) | 4 setup errors, 15 deselected | Local PostgreSQL connection refused; no claim that the later 19-test collection passed. |

Local user paths and test email addresses were redacted. The database-unavailable report is an explicitly identified excerpt; repetitive traceback sections were omitted without altering error outcomes. These historical runs predate this publication and are not presented as checks against a pinned current application commit.

For this research publication, only the CPU [saved-result verification](../../evaluation/verification_report.json), artifact hashes, documentation links and security checks were executed. The application suite was not rerun against a live database, and no model inference was invoked.
