# Changelog

This file records every notable change to Simple Topic Modeling.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
The versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Version 2 replaces version 1, which was a Streamlit app that ran through stlite. The two share
no code. Version 1 stays at the tag `v1.0.0` and the branch `legacy/streamlit`, and it receives no
further work.

## [2.0.0-alpha] - 2026-12-30

### Added

- Add corpus import, cleaning and stop-word modules
- Add the topic model, the result object and the diagnostics
- Add the CSV, JSON and ZIP exports
- Add the marimo app, the demo corpus and the chart data layer
- Add the topic map, heatmap, word cloud and document explorer
- Add the metadata and diagnostics tabs and the ZIP export
- Warn about a large corpus and offer sampling
- **Breaking:** Release as version 2.0.0
- **Breaking:** Replace the demo corpus with 1914 Swiss newspaper articles
- Add the onboarding text for a first-time user
- Hide the tuning controls and start the demo at six topics
- Make a run repeatable and credit the corpus and the author
- Add a long-document mode with a position view (#29)
- Import text-based PDF files in the browser with pypdf (#30)
- Add Run demo and Use my own data actions (#34)
- Share one selected topic across views (#35)
- Rerun from the configuration-changed notice (#36)
- Rename single-document modes by intent (#37)
- Rename a topic from its detail view (#38)
- Explain the diagnostics and compare runs (#39)
- Make the research package the primary export (#40)
- Add a book demo that shows the ordered-text mode (#44)
- Replace the Run sidebar with the About section (#45)
- Show the topic number on each bubble (#53)
- Explain how to read the topic map and the document map (#54)
- Add the figures to project.zip (#57)

### Build and tooling

- Scaffold project, tooling gate and WASM export path
- Add the workflows, the health files and Dependabot
- Ship version 2 as 2.0.0a0
- Bump the actions-all group across 1 directory with 8 updates (#26)
- Bump the actions-all group with 3 updates (#48)
- Refresh the lockfile for marimo 0.25 (#51)
- Delete PLAN.md (#58)
- Update dependencies and actions, fix known vulnerabilities
- Allow the pillow ImageMath advisory in the dependency review

### Changed

- **Breaking:** Rename the project to Simple Topic Modeling

### Documentation

- Expand the README and record the project decisions
- Record the move to the remote and the version 1 retirement
- Write the changelog for version 2.0.0
- Update the changelog

### Fixed

- Reject ambiguous multi-file uploads (#33)

### Tests

- Run the notebook with a fitted result (#52)

