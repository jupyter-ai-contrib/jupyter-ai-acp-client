# Changelog

<!-- <START NEW CHANGELOG ENTRY> -->

## 0.4.0

([Full Changelog](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/compare/v0.3.1...3cc7158fdca9607f644bb0e0f5eae7983e61a31c))

### Enhancements made

- Add an option to hide ACP config options from the toolbar [#231](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/231) ([@jtpio](https://github.com/jtpio), [@brichet](https://github.com/brichet), [@jarrodmillman](https://github.com/jarrodmillman))
- Show a notice when a response stops early [#228](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/228) ([@jtpio](https://github.com/jtpio), [@jarrodmillman](https://github.com/jarrodmillman))
- Add Pi persona [#227](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/227) ([@jtpio](https://github.com/jtpio), [@jarrodmillman](https://github.com/jarrodmillman))

### Bugs fixed

- Small ACP client fixes [#226](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/226) ([@jtpio](https://github.com/jtpio), [@jarrodmillman](https://github.com/jarrodmillman))
- Require agent-client-protocol 0.12.1 to keep session updates ordered [#222](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/222) ([@jtpio](https://github.com/jtpio), [@jarrodmillman](https://github.com/jarrodmillman))
- Keep slash commands at the start of the prompt [#221](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/221) ([@jtpio](https://github.com/jtpio), [@jarrodmillman](https://github.com/jarrodmillman))
- Exclude `PersonaNotAuthenticated` from `acp_server_init` failure [#220](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/220) ([@jtpio](https://github.com/jtpio), [@bhavana-nair](https://github.com/bhavana-nair), [@jarrodmillman](https://github.com/jarrodmillman))
- Detect Claude auth errors by ACP error code, not message text [#215](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/215) ([@sarankumar1325](https://github.com/sarankumar1325), [@jarrodmillman](https://github.com/jarrodmillman), [@jtpio](https://github.com/jtpio))
- Remove redundant `set_status` call on message creation [#209](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/209) ([@jtpio](https://github.com/jtpio), [@brichet](https://github.com/brichet))

### Maintenance and upkeep improvements

- Remove the dependency list from the README [#232](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/232) ([@jtpio](https://github.com/jtpio), [@jarrodmillman](https://github.com/jarrodmillman))
- Use pre-commit [#230](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/230) ([@jarrodmillman](https://github.com/jarrodmillman), [@jtpio](https://github.com/jtpio))
- Bump subpackage pins [#229](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/229) ([@jarrodmillman](https://github.com/jarrodmillman), [@jtpio](https://github.com/jtpio))
- Ignore unknown ACP extension notifications [#225](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/225) ([@jtpio](https://github.com/jtpio), [@jarrodmillman](https://github.com/jarrodmillman))
- Test context deferred past slash commands [#224](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/224) ([@jarrodmillman](https://github.com/jarrodmillman), [@jtpio](https://github.com/jtpio))
- Drop Python 3.10 [#223](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/223) ([@jtpio](https://github.com/jtpio), [@jarrodmillman](https://github.com/jarrodmillman))
- Align the README requirements with the code [#219](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/219) ([@jtpio](https://github.com/jtpio), [@jarrodmillman](https://github.com/jarrodmillman))
- Update deprecated ACP adapter package names [#217](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/217) ([@jtpio](https://github.com/jtpio))
- Support opencode v2 in OpenCode ACP persona [#216](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/216) ([@farukerdem34](https://github.com/farukerdem34), [@brichet](https://github.com/brichet))
- Switch to jupyter-builder [#205](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/205) ([@jtpio](https://github.com/jtpio), [@brichet](https://github.com/brichet))
- Reuse components from `jupyter-chat-components` [#95](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/95) ([@jtpio](https://github.com/jtpio), [@brichet](https://github.com/brichet))

### Other merged PRs

- Fix ACP persona auth polling [#211](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/211) ([@nightcityblade](https://github.com/nightcityblade), [@jarrodmillman](https://github.com/jarrodmillman))

### Contributors to this release

The following people contributed discussions, new ideas, code and documentation contributions, and review.
See [our definition of contributors](https://github-activity.readthedocs.io/en/latest/use/#how-does-this-tool-define-contributions-in-the-reports).

([GitHub contributors page for this release](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/graphs/contributors?from=2026-09-28&to=2026-12-10&type=c))

@bhavana-nair ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Abhavana-nair+updated%3A2026-09-28..2026-12-10&type=Issues)) | @brichet ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Abrichet+updated%3A2026-09-28..2026-12-10&type=Issues)) | @farukerdem34 ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Afarukerdem34+updated%3A2026-09-28..2026-12-10&type=Issues)) | @jarrodmillman ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Ajarrodmillman+updated%3A2026-09-28..2026-12-10&type=Issues)) | @jtpio ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Ajtpio+updated%3A2026-09-28..2026-12-10&type=Issues)) | @nightcityblade ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Anightcityblade+updated%3A2026-09-28..2026-12-10&type=Issues)) | @sarankumar1325 ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Asarankumar1325+updated%3A2026-09-28..2026-12-10&type=Issues))

<!-- <END NEW CHANGELOG ENTRY> -->

## 0.4.0b0

([Full Changelog](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/compare/v0.4.0a1...82132566befe4cb1f7cf9fe1850ed4e8c29a3db4))

### Enhancements made

- Show a notice when a response stops early [#228](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/228) ([@jtpio](https://github.com/jtpio), [@jarrodmillman](https://github.com/jarrodmillman))
- Add Pi persona [#227](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/227) ([@jtpio](https://github.com/jtpio), [@jarrodmillman](https://github.com/jarrodmillman))

### Bugs fixed

- Small ACP client fixes [#226](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/226) ([@jtpio](https://github.com/jtpio), [@jarrodmillman](https://github.com/jarrodmillman))
- Require agent-client-protocol 0.12.1 to keep session updates ordered [#222](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/222) ([@jtpio](https://github.com/jtpio), [@jarrodmillman](https://github.com/jarrodmillman))
- Keep slash commands at the start of the prompt [#221](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/221) ([@jtpio](https://github.com/jtpio), [@jarrodmillman](https://github.com/jarrodmillman))
- Exclude `PersonaNotAuthenticated` from `acp_server_init` failure [#220](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/220) ([@jtpio](https://github.com/jtpio), [@bhavana-nair](https://github.com/bhavana-nair), [@jarrodmillman](https://github.com/jarrodmillman))
- Detect Claude auth errors by ACP error code, not message text [#215](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/215) ([@sarankumar1325](https://github.com/sarankumar1325), [@jarrodmillman](https://github.com/jarrodmillman), [@jtpio](https://github.com/jtpio))

### Maintenance and upkeep improvements

- Use pre-commit [#230](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/230) ([@jarrodmillman](https://github.com/jarrodmillman), [@jtpio](https://github.com/jtpio))
- Bump subpackage pins [#229](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/229) ([@jarrodmillman](https://github.com/jarrodmillman), [@jtpio](https://github.com/jtpio))
- Ignore unknown ACP extension notifications [#225](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/225) ([@jtpio](https://github.com/jtpio), [@jarrodmillman](https://github.com/jarrodmillman))
- Test context deferred past slash commands [#224](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/224) ([@jarrodmillman](https://github.com/jarrodmillman), [@jtpio](https://github.com/jtpio))
- Drop Python 3.10 [#223](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/223) ([@jtpio](https://github.com/jtpio), [@jarrodmillman](https://github.com/jarrodmillman))
- Align the README requirements with the code [#219](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/219) ([@jtpio](https://github.com/jtpio), [@jarrodmillman](https://github.com/jarrodmillman))

### Other merged PRs

- Fix ACP persona auth polling [#211](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/211) ([@nightcityblade](https://github.com/nightcityblade), [@jarrodmillman](https://github.com/jarrodmillman))

### Contributors to this release

The following people contributed discussions, new ideas, code and documentation contributions, and review.
See [our definition of contributors](https://github-activity.readthedocs.io/en/latest/use/#how-does-this-tool-define-contributions-in-the-reports).

([GitHub contributors page for this release](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/graphs/contributors?from=2026-11-19&to=2026-12-09&type=c))

@bhavana-nair ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Abhavana-nair+updated%3A2026-11-19..2026-12-09&type=Issues)) | @jarrodmillman ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Ajarrodmillman+updated%3A2026-11-19..2026-12-09&type=Issues)) | @jtpio ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Ajtpio+updated%3A2026-11-19..2026-12-09&type=Issues)) | @nightcityblade ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Anightcityblade+updated%3A2026-11-19..2026-12-09&type=Issues)) | @sarankumar1325 ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Asarankumar1325+updated%3A2026-11-19..2026-12-09&type=Issues))

## 0.4.0a1

([Full Changelog](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/compare/v0.4.0a0...f0b71a4449efe162aa455ce48107c5867af9da01))

### Bugs fixed

- Remove redundant `set_status` call on message creation [#209](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/209) ([@jtpio](https://github.com/jtpio), [@brichet](https://github.com/brichet))

### Maintenance and upkeep improvements

- Update deprecated ACP adapter package names [#217](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/217) ([@jtpio](https://github.com/jtpio))
- Support opencode v2 in OpenCode ACP persona [#216](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/216) ([@farukerdem34](https://github.com/farukerdem34), [@brichet](https://github.com/brichet))
- Switch to jupyter-builder [#205](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/205) ([@jtpio](https://github.com/jtpio), [@brichet](https://github.com/brichet))

### Contributors to this release

The following people contributed discussions, new ideas, code and documentation contributions, and review.
See [our definition of contributors](https://github-activity.readthedocs.io/en/latest/use/#how-does-this-tool-define-contributions-in-the-reports).

([GitHub contributors page for this release](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/graphs/contributors?from=2026-10-02&to=2026-11-19&type=c))

@brichet ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Abrichet+updated%3A2026-10-02..2026-11-19&type=Issues)) | @farukerdem34 ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Afarukerdem34+updated%3A2026-10-02..2026-11-19&type=Issues)) | @jtpio ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Ajtpio+updated%3A2026-10-02..2026-11-19&type=Issues))

## 0.4.0a0

([Full Changelog](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/compare/v0.3.1...2e2c8147d73c1026f9c7d87ae84850d893a680db))

### Maintenance and upkeep improvements

- Reuse components from `jupyter-chat-components` [#95](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/95) ([@jtpio](https://github.com/jtpio), [@brichet](https://github.com/brichet))

### Contributors to this release

The following people contributed discussions, new ideas, code and documentation contributions, and review.
See [our definition of contributors](https://github-activity.readthedocs.io/en/latest/use/#how-does-this-tool-define-contributions-in-the-reports).

([GitHub contributors page for this release](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/graphs/contributors?from=2026-09-28&to=2026-10-02&type=c))

@brichet ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Abrichet+updated%3A2026-09-28..2026-10-02&type=Issues)) | @jtpio ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Ajtpio+updated%3A2026-09-28..2026-10-02&type=Issues))

## 0.3.1

([Full Changelog](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/compare/v0.3.0...692d373c4cbcc05b6ff545f644527f097cb4cab5))

### Enhancements made

- Start auth resume poll in handle_message_no_auth [#202](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/202) ([@bhavana-nair](https://github.com/bhavana-nair), [@dlqqq](https://github.com/dlqqq))

### Bugs fixed

- Route ACP auth through PersonaAuthManager [#199](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/199) ([@bhavana-nair](https://github.com/bhavana-nair), [@dlqqq](https://github.com/dlqqq))

### Contributors to this release

The following people contributed discussions, new ideas, code and documentation contributions, and review.
See [our definition of contributors](https://github-activity.readthedocs.io/en/latest/use/#how-does-this-tool-define-contributions-in-the-reports).

([GitHub contributors page for this release](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/graphs/contributors?from=2026-09-03&to=2026-09-28&type=c))

@bhavana-nair ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Abhavana-nair+updated%3A2026-09-03..2026-09-28&type=Issues)) | @dlqqq ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Adlqqq+updated%3A2026-09-03..2026-09-28&type=Issues))

## 0.3.1a2

([Full Changelog](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/compare/v0.3.1a1...692d373c4cbcc05b6ff545f644527f097cb4cab5))

### Enhancements made

- Start auth resume poll in handle_message_no_auth [#202](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/202) ([@bhavana-nair](https://github.com/bhavana-nair), [@dlqqq](https://github.com/dlqqq))

### Contributors to this release

The following people contributed discussions, new ideas, code and documentation contributions, and review.
See [our definition of contributors](https://github-activity.readthedocs.io/en/latest/use/#how-does-this-tool-define-contributions-in-the-reports).

([GitHub contributors page for this release](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/graphs/contributors?from=2026-09-25&to=2026-09-25&type=c))

@bhavana-nair ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Abhavana-nair+updated%3A2026-09-25..2026-09-25&type=Issues)) | @dlqqq ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Adlqqq+updated%3A2026-09-25..2026-09-25&type=Issues))

## 0.3.1a1

([Full Changelog](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/compare/v0.3.1a0))

### Contributors to this release

The following people contributed discussions, new ideas, code and documentation contributions, and review.
See [our definition of contributors](https://github-activity.readthedocs.io/en/latest/use/#how-does-this-tool-define-contributions-in-the-reports).

([GitHub contributors page for this release](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/graphs/contributors?from=2026-09-25&to=2026-09-25&type=c))

## 0.3.1a0

([Full Changelog](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/compare/v0.3.0...b840fe1495d7275c4d86950969ee3d1607fa322c))

### Bugs fixed

- Route ACP auth through PersonaAuthManager [#199](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/199) ([@bhavana-nair](https://github.com/bhavana-nair), [@dlqqq](https://github.com/dlqqq))

### Contributors to this release

The following people contributed discussions, new ideas, code and documentation contributions, and review.
See [our definition of contributors](https://github-activity.readthedocs.io/en/latest/use/#how-does-this-tool-define-contributions-in-the-reports).

([GitHub contributors page for this release](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/graphs/contributors?from=2026-09-03&to=2026-09-25&type=c))

@bhavana-nair ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Abhavana-nair+updated%3A2026-09-03..2026-09-25&type=Issues)) | @dlqqq ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Adlqqq+updated%3A2026-09-03..2026-09-25&type=Issues))

## 0.3.0

([Full Changelog](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/compare/v0.2.1...12eb81d601294b7c8e310dab0b93a75f4a8fd606))

### Enhancements made

- Stop agents from editing notebooks directly [#188](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/188) ([@bhavana-nair](https://github.com/bhavana-nair), [@dlqqq](https://github.com/dlqqq))
- Spawn the ACP agent lazily via a prepare() lifecycle hook [#182](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/182) ([@bhavana-nair](https://github.com/bhavana-nair), [@dlqqq](https://github.com/dlqqq))
- Decouple ACP client from YChat [#173](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/173) ([@bhavana-nair](https://github.com/bhavana-nair), [@dlqqq](https://github.com/dlqqq))

### Bugs fixed

- prepare() waits for login in instead of fast-failing [#187](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/187) ([@bhavana-nair](https://github.com/bhavana-nair), [@dlqqq](https://github.com/dlqqq))
- Remove duplicate handle_uncaught_exception [#184](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/184) ([@bhavana-nair](https://github.com/bhavana-nair), [@dlqqq](https://github.com/dlqqq))

### Maintenance and upkeep improvements

- Prep official release [#194](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/194) ([@dlqqq](https://github.com/dlqqq))
- Bump chat and persona-manager to latest [#190](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/190) ([@dlqqq](https://github.com/dlqqq))
- Migrate to persona-manager set_status/clear_status API [#180](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/180) ([@dlqqq](https://github.com/dlqqq))
- Add E2E test matrix [#178](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/178) ([@dlqqq](https://github.com/dlqqq))

### Other merged PRs

- Bump the npm-security-updates group across 1 directory with 3 updates [#179](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/179) ([@dlqqq](https://github.com/dlqqq))
- Bump the npm-security-updates group across 1 directory with 21 updates [#176](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/176) ([@dlqqq](https://github.com/dlqqq))
- Bump the npm-security-updates-ui-tests group across 1 directory with 6 updates [#175](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/175) ([@dlqqq](https://github.com/dlqqq))
- Group Dependabot npm security updates into a single PR [#174](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/174) ([@srdas](https://github.com/srdas))

### Contributors to this release

The following people contributed discussions, new ideas, code and documentation contributions, and review.
See [our definition of contributors](https://github-activity.readthedocs.io/en/latest/use/#how-does-this-tool-define-contributions-in-the-reports).

([GitHub contributors page for this release](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/graphs/contributors?from=2026-07-27&to=2026-09-03&type=c))

@bhavana-nair ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Abhavana-nair+updated%3A2026-07-27..2026-09-03&type=Issues)) | @dlqqq ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Adlqqq+updated%3A2026-07-27..2026-09-03&type=Issues)) | @srdas ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Asrdas+updated%3A2026-07-27..2026-09-03&type=Issues))

## 0.3.0rc1

([Full Changelog](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/compare/v0.3.0rc0...006b0997726bdde61bb8d3ab0cc8925b5dbd10a3))

### Enhancements made

- Stop agents from editing notebooks directly [#188](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/188) ([@bhavana-nair](https://github.com/bhavana-nair), [@dlqqq](https://github.com/dlqqq))

### Contributors to this release

The following people contributed discussions, new ideas, code and documentation contributions, and review.
See [our definition of contributors](https://github-activity.readthedocs.io/en/latest/use/#how-does-this-tool-define-contributions-in-the-reports).

([GitHub contributors page for this release](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/graphs/contributors?from=2026-08-28&to=2026-08-28&type=c))

@bhavana-nair ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Abhavana-nair+updated%3A2026-08-28..2026-08-28&type=Issues)) | @dlqqq ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Adlqqq+updated%3A2026-08-28..2026-08-28&type=Issues))

## 0.3.0rc0

([Full Changelog](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/compare/v0.3.0a2...5b167b0555e56723866ff3ab5e9731df0f001080))

### Bugs fixed

- prepare() waits for login in instead of fast-failing [#187](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/187) ([@bhavana-nair](https://github.com/bhavana-nair), [@dlqqq](https://github.com/dlqqq))

### Maintenance and upkeep improvements

- Bump chat and persona-manager to latest [#190](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/190) ([@dlqqq](https://github.com/dlqqq))

### Contributors to this release

The following people contributed discussions, new ideas, code and documentation contributions, and review.
See [our definition of contributors](https://github-activity.readthedocs.io/en/latest/use/#how-does-this-tool-define-contributions-in-the-reports).

([GitHub contributors page for this release](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/graphs/contributors?from=2026-08-26&to=2026-08-28&type=c))

@bhavana-nair ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Abhavana-nair+updated%3A2026-08-26..2026-08-28&type=Issues)) | @dlqqq ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Adlqqq+updated%3A2026-08-26..2026-08-28&type=Issues))

## 0.3.0a2

([Full Changelog](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/compare/v0.3.0a1...6632843bfccde5a30c64506a7ffbbaef68c59da0))

### Bugs fixed

- Remove duplicate handle_uncaught_exception [#184](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/184) ([@bhavana-nair](https://github.com/bhavana-nair), [@dlqqq](https://github.com/dlqqq))

### Contributors to this release

The following people contributed discussions, new ideas, code and documentation contributions, and review.
See [our definition of contributors](https://github-activity.readthedocs.io/en/latest/use/#how-does-this-tool-define-contributions-in-the-reports).

([GitHub contributors page for this release](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/graphs/contributors?from=2026-08-24&to=2026-08-26&type=c))

@bhavana-nair ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Abhavana-nair+updated%3A2026-08-24..2026-08-26&type=Issues)) | @dlqqq ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Adlqqq+updated%3A2026-08-24..2026-08-26&type=Issues))

## 0.3.0a1

([Full Changelog](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/compare/v0.3.0a0...b30a6fb22e8150eb4db56267faa37ac257acf208))

### Enhancements made

- Spawn the ACP agent lazily via a prepare() lifecycle hook [#182](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/182) ([@bhavana-nair](https://github.com/bhavana-nair), [@dlqqq](https://github.com/dlqqq))

### Maintenance and upkeep improvements

- Migrate to persona-manager set_status/clear_status API [#180](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/180) ([@dlqqq](https://github.com/dlqqq))

### Contributors to this release

The following people contributed discussions, new ideas, code and documentation contributions, and review.
See [our definition of contributors](https://github-activity.readthedocs.io/en/latest/use/#how-does-this-tool-define-contributions-in-the-reports).

([GitHub contributors page for this release](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/graphs/contributors?from=2026-08-20&to=2026-08-24&type=c))

@bhavana-nair ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Abhavana-nair+updated%3A2026-08-20..2026-08-24&type=Issues)) | @dlqqq ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Adlqqq+updated%3A2026-08-20..2026-08-24&type=Issues))

## 0.3.0a0

([Full Changelog](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/compare/v0.2.1...ae520b418d57015c1651859fb33268f788327815))

### Enhancements made

- Decouple ACP client from YChat [#173](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/173) ([@bhavana-nair](https://github.com/bhavana-nair), [@dlqqq](https://github.com/dlqqq))

### Maintenance and upkeep improvements

- Add E2E test matrix [#178](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/178) ([@dlqqq](https://github.com/dlqqq))

### Other merged PRs

- Bump the npm-security-updates group across 1 directory with 3 updates [#179](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/179) ([@dlqqq](https://github.com/dlqqq))
- Bump the npm-security-updates group across 1 directory with 21 updates [#176](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/176) ([@dlqqq](https://github.com/dlqqq))
- Bump the npm-security-updates-ui-tests group across 1 directory with 6 updates [#175](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/175) ([@dlqqq](https://github.com/dlqqq))
- Group Dependabot npm security updates into a single PR [#174](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/174) ([@srdas](https://github.com/srdas))

### Contributors to this release

The following people contributed discussions, new ideas, code and documentation contributions, and review.
See [our definition of contributors](https://github-activity.readthedocs.io/en/latest/use/#how-does-this-tool-define-contributions-in-the-reports).

([GitHub contributors page for this release](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/graphs/contributors?from=2026-07-27&to=2026-08-20&type=c))

@bhavana-nair ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Abhavana-nair+updated%3A2026-07-27..2026-08-20&type=Issues)) | @dlqqq ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Adlqqq+updated%3A2026-07-27..2026-08-20&type=Issues)) | @srdas ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Asrdas+updated%3A2026-07-27..2026-08-20&type=Issues))

## 0.2.1

([Full Changelog](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/compare/v0.2.0...b1364042d2c1374762a6eae20e53a5c7f5cf4fc7))

### Bugs fixed

- Fix missing import [#153](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/153) ([@srdas](https://github.com/srdas), [@dlqqq](https://github.com/dlqqq))

### Contributors to this release

The following people contributed discussions, new ideas, code and documentation contributions, and review.
See [our definition of contributors](https://github-activity.readthedocs.io/en/latest/use/#how-does-this-tool-define-contributions-in-the-reports).

([GitHub contributors page for this release](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/graphs/contributors?from=2026-07-22&to=2026-07-27&type=c))

@dlqqq ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Adlqqq+updated%3A2026-07-22..2026-07-27&type=Issues)) | @srdas ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Asrdas+updated%3A2026-07-22..2026-07-27&type=Issues))

## 0.2.0

([Full Changelog](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/compare/v0.1.5...4dc07a90698ee5cf2d1bdae62307b86de50008ba))

### Enhancements made

- Drop the input controls moved to persona-manager [#140](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/140) ([@andrii-i](https://github.com/andrii-i), [@dlqqq](https://github.com/dlqqq))
- Cancel responses via persona-manager instead of a custom ACP stop route [#139](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/139) ([@dlqqq](https://github.com/dlqqq), [@andrii-i](https://github.com/andrii-i))
- Implement the persona-manager awareness API in the ACP adapter [#138](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/138) ([@dlqqq](https://github.com/dlqqq), [@andrii-i](https://github.com/andrii-i))
- Stamp persona/model/settings into message metadata; drop the active-persona REST [#135](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/135) ([@dlqqq](https://github.com/dlqqq), [@andrii-i](https://github.com/andrii-i))
- Show context, token, and cost usage for the active persona in the chat input [#133](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/133) ([@andrii-i](https://github.com/andrii-i), [@dlqqq](https://github.com/dlqqq))
- Add session controls and a persona selector to the chat input [#129](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/129) ([@andrii-i](https://github.com/andrii-i), [@dlqqq](https://github.com/dlqqq))
- Add Kilo ACP persona [#127](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/127) ([@dominikbayerl](https://github.com/dominikbayerl), [@andrii-i](https://github.com/andrii-i))

### Bugs fixed

- Fix README [#131](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/131) ([@andrii-i](https://github.com/andrii-i), [@dlqqq](https://github.com/dlqqq))

### Maintenance and upkeep improvements

- Scope Kiro ACP workarounds to a KiroAcpClient subclass [#142](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/142) ([@dlqqq](https://github.com/dlqqq), [@andrii-i](https://github.com/andrii-i))
- Add E2E test harness with fake ACP agents [#137](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/137) ([@dlqqq](https://github.com/dlqqq), [@andrii-i](https://github.com/andrii-i))
- Remove deprecated Gemini CLI persona [#130](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/130) ([@srdas](https://github.com/srdas), [@andrii-i](https://github.com/andrii-i), [@dlqqq](https://github.com/dlqqq))

### Contributors to this release

The following people contributed discussions, new ideas, code and documentation contributions, and review.
See [our definition of contributors](https://github-activity.readthedocs.io/en/latest/use/#how-does-this-tool-define-contributions-in-the-reports).

([GitHub contributors page for this release](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/graphs/contributors?from=2026-05-20&to=2026-07-22&type=c))

@andrii-i ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Aandrii-i+updated%3A2026-05-20..2026-07-22&type=Issues)) | @dlqqq ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Adlqqq+updated%3A2026-05-20..2026-07-22&type=Issues)) | @dominikbayerl ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Adominikbayerl+updated%3A2026-05-20..2026-07-22&type=Issues)) | @srdas ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Asrdas+updated%3A2026-05-20..2026-07-22&type=Issues))

## 0.2.0rc1

([Full Changelog](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/compare/v0.2.0rc0...4dc07a90698ee5cf2d1bdae62307b86de50008ba))

### Maintenance and upkeep improvements

- Scope Kiro ACP workarounds to a KiroAcpClient subclass [#142](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/142) ([@dlqqq](https://github.com/dlqqq), [@andrii-i](https://github.com/andrii-i))

### Contributors to this release

The following people contributed discussions, new ideas, code and documentation contributions, and review.
See [our definition of contributors](https://github-activity.readthedocs.io/en/latest/use/#how-does-this-tool-define-contributions-in-the-reports).

([GitHub contributors page for this release](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/graphs/contributors?from=2026-07-16&to=2026-07-18&type=c))

@andrii-i ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Aandrii-i+updated%3A2026-07-16..2026-07-18&type=Issues)) | @dlqqq ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Adlqqq+updated%3A2026-07-16..2026-07-18&type=Issues))

## 0.2.0rc0

([Full Changelog](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/compare/v0.2.0b1...5925a99938246671dfbf847539473d25173440bd))

### Enhancements made

- Drop the input controls moved to persona-manager [#140](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/140) ([@andrii-i](https://github.com/andrii-i), [@dlqqq](https://github.com/dlqqq))
- Cancel responses via persona-manager instead of a custom ACP stop route [#139](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/139) ([@dlqqq](https://github.com/dlqqq), [@andrii-i](https://github.com/andrii-i))

### Contributors to this release

The following people contributed discussions, new ideas, code and documentation contributions, and review.
See [our definition of contributors](https://github-activity.readthedocs.io/en/latest/use/#how-does-this-tool-define-contributions-in-the-reports).

([GitHub contributors page for this release](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/graphs/contributors?from=2026-07-15&to=2026-07-16&type=c))

@andrii-i ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Aandrii-i+updated%3A2026-07-15..2026-07-16&type=Issues)) | @dlqqq ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Adlqqq+updated%3A2026-07-15..2026-07-16&type=Issues))

## 0.2.0b1

([Full Changelog](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/compare/v0.2.0b0...73bd7aa758fa2408f2839c125679b5c5d06d76c5))

### Enhancements made

- Implement the persona-manager awareness API in the ACP adapter [#138](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/138) ([@dlqqq](https://github.com/dlqqq), [@andrii-i](https://github.com/andrii-i))
- Stamp persona/model/settings into message metadata; drop the active-persona REST [#135](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/135) ([@dlqqq](https://github.com/dlqqq), [@andrii-i](https://github.com/andrii-i))
- Show context, token, and cost usage for the active persona in the chat input [#133](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/133) ([@andrii-i](https://github.com/andrii-i), [@dlqqq](https://github.com/dlqqq))

### Maintenance and upkeep improvements

- Add E2E test harness with fake ACP agents [#137](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/137) ([@dlqqq](https://github.com/dlqqq), [@andrii-i](https://github.com/andrii-i))

### Contributors to this release

The following people contributed discussions, new ideas, code and documentation contributions, and review.
See [our definition of contributors](https://github-activity.readthedocs.io/en/latest/use/#how-does-this-tool-define-contributions-in-the-reports).

([GitHub contributors page for this release](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/graphs/contributors?from=2026-07-01&to=2026-07-15&type=c))

@andrii-i ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Aandrii-i+updated%3A2026-07-01..2026-07-15&type=Issues)) | @dlqqq ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Adlqqq+updated%3A2026-07-01..2026-07-15&type=Issues))

## 0.2.0b0

([Full Changelog](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/compare/v0.1.5...d6c67eea942dd7af350308f6271c4b36b2645ae2))

### Enhancements made

- Add session controls and a persona selector to the chat input [#129](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/129) ([@andrii-i](https://github.com/andrii-i), [@dlqqq](https://github.com/dlqqq))
- Add Kilo ACP persona [#127](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/127) ([@dominikbayerl](https://github.com/dominikbayerl), [@andrii-i](https://github.com/andrii-i))

### Bugs fixed

- Fix README [#131](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/131) ([@andrii-i](https://github.com/andrii-i), [@dlqqq](https://github.com/dlqqq))

### Maintenance and upkeep improvements

- Remove deprecated Gemini CLI persona [#130](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/130) ([@srdas](https://github.com/srdas), [@andrii-i](https://github.com/andrii-i), [@dlqqq](https://github.com/dlqqq))

### Contributors to this release

The following people contributed discussions, new ideas, code and documentation contributions, and review.
See [our definition of contributors](https://github-activity.readthedocs.io/en/latest/use/#how-does-this-tool-define-contributions-in-the-reports).

([GitHub contributors page for this release](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/graphs/contributors?from=2026-05-20&to=2026-07-01&type=c))

@andrii-i ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Aandrii-i+updated%3A2026-05-20..2026-07-01&type=Issues)) | @dlqqq ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Adlqqq+updated%3A2026-05-20..2026-07-01&type=Issues)) | @dominikbayerl ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Adominikbayerl+updated%3A2026-05-20..2026-07-01&type=Issues)) | @srdas ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Asrdas+updated%3A2026-05-20..2026-07-01&type=Issues))

## 0.1.5

([Full Changelog](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/compare/v0.1.4...21e105d8f26306fd76c99f656997b8113f491901))

### Enhancements made

- Show structured error info for ACP RequestError [#123](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/123) ([@dlqqq](https://github.com/dlqqq), [@aws-sssjwang](https://github.com/aws-sssjwang), [@joshuatowner](https://github.com/joshuatowner))
- fix: resume after auth answers request directly instead of recapping [#122](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/122) ([@aws-sssjwang](https://github.com/aws-sssjwang), [@dlqqq](https://github.com/dlqqq), [@joshuatowner](https://github.com/joshuatowner))

### Contributors to this release

The following people contributed discussions, new ideas, code and documentation contributions, and review.
See [our definition of contributors](https://github-activity.readthedocs.io/en/latest/use/#how-does-this-tool-define-contributions-in-the-reports).

([GitHub contributors page for this release](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/graphs/contributors?from=2026-05-19&to=2026-05-20&type=c))

@aws-sssjwang ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Aaws-sssjwang+updated%3A2026-05-19..2026-05-20&type=Issues)) | @dlqqq ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Adlqqq+updated%3A2026-05-19..2026-05-20&type=Issues)) | @joshuatowner ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Ajoshuatowner+updated%3A2026-05-19..2026-05-20&type=Issues))

## 0.1.4

([Full Changelog](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/compare/v0.1.3...7e16473d8ad5b74c5f23d617f2bcdbee68ffd3b0))

### Enhancements made

- Proactively resume user request after signing in [#117](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/117) ([@dlqqq](https://github.com/dlqqq), [@aws-sssjwang](https://github.com/aws-sssjwang))
- Use fenced code blocks for login commands so copy button renders [#116](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/116) ([@dlqqq](https://github.com/dlqqq), [@joshuatowner](https://github.com/joshuatowner))
- Improved Gemini persona latency [#104](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/104) ([@srdas](https://github.com/srdas), [@dlqqq](https://github.com/dlqqq))

### Bugs fixed

- Avoid sending empty messages [#112](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/112) ([@dlqqq](https://github.com/dlqqq), [@joshuatowner](https://github.com/joshuatowner))
- fix: change cwd to chat parent dir [#98](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/98) ([@qwertycxz](https://github.com/qwertycxz), [@dlqqq](https://github.com/dlqqq))

### Contributors to this release

The following people contributed discussions, new ideas, code and documentation contributions, and review.
See [our definition of contributors](https://github-activity.readthedocs.io/en/latest/use/#how-does-this-tool-define-contributions-in-the-reports).

([GitHub contributors page for this release](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/graphs/contributors?from=2026-04-21&to=2026-05-19&type=c))

@aws-sssjwang ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Aaws-sssjwang+updated%3A2026-04-21..2026-05-19&type=Issues)) | @dlqqq ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Adlqqq+updated%3A2026-04-21..2026-05-19&type=Issues)) | @joshuatowner ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Ajoshuatowner+updated%3A2026-04-21..2026-05-19&type=Issues)) | @qwertycxz ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Aqwertycxz+updated%3A2026-04-21..2026-05-19&type=Issues)) | @srdas ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Asrdas+updated%3A2026-04-21..2026-05-19&type=Issues))

## 0.1.3

([Full Changelog](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/compare/v0.1.3a0...b99e75b2b95c9d96d7e6af5235011e407df51a4b))

### Enhancements made

- Add GitHub Copilot ACP Persona [#93](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/93) ([@jtpio](https://github.com/jtpio), [@dlqqq](https://github.com/dlqqq), [@joshuatowner](https://github.com/joshuatowner))

### Contributors to this release

The following people contributed discussions, new ideas, code and documentation contributions, and review.
See [our definition of contributors](https://github-activity.readthedocs.io/en/latest/use/#how-does-this-tool-define-contributions-in-the-reports).

([GitHub contributors page for this release](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/graphs/contributors?from=2026-04-16&to=2026-04-21&type=c))

@dlqqq ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Adlqqq+updated%3A2026-04-16..2026-04-21&type=Issues)) | @joshuatowner ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Ajoshuatowner+updated%3A2026-04-16..2026-04-21&type=Issues)) | @jtpio ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Ajtpio+updated%3A2026-04-16..2026-04-21&type=Issues))

## 0.1.3a0

([Full Changelog](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/compare/v0.1.2...60202bcb73b69b82964c1ad98042cdcbed9da3f2))

### Enhancements made

- Update kiro-cli version [#99](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/99) ([@3coins](https://github.com/3coins), [@andrii-i](https://github.com/andrii-i))
- Add `load_session()` fallback in `_init_client_session()` to recover from stale sessions [#94](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/94) ([@andrii-i](https://github.com/andrii-i), [@3coins](https://github.com/3coins), [@dlqqq](https://github.com/dlqqq))

### Contributors to this release

The following people contributed discussions, new ideas, code and documentation contributions, and review.
See [our definition of contributors](https://github-activity.readthedocs.io/en/latest/use/#how-does-this-tool-define-contributions-in-the-reports).

([GitHub contributors page for this release](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/graphs/contributors?from=2026-04-07&to=2026-04-16&type=c))

@3coins ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3A3coins+updated%3A2026-04-07..2026-04-16&type=Issues)) | @andrii-i ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Aandrii-i+updated%3A2026-04-07..2026-04-16&type=Issues)) | @dlqqq ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Adlqqq+updated%3A2026-04-07..2026-04-16&type=Issues))

## 0.1.2

([Full Changelog](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/compare/v0.1.1...aeb5aa5cb89c45319269ec9c38c7305dee3c691d))

### Enhancements made

- Improve safety in persona shutdown [#90](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/90) ([@dlqqq](https://github.com/dlqqq), [@andrii-i](https://github.com/andrii-i))

### Contributors to this release

The following people contributed discussions, new ideas, code and documentation contributions, and review.
See [our definition of contributors](https://github-activity.readthedocs.io/en/latest/use/#how-does-this-tool-define-contributions-in-the-reports).

([GitHub contributors page for this release](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/graphs/contributors?from=2026-04-03&to=2026-04-07&type=c))

@andrii-i ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Aandrii-i+updated%3A2026-04-03..2026-04-07&type=Issues)) | @dlqqq ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Adlqqq+updated%3A2026-04-03..2026-04-07&type=Issues))

## 0.1.1

([Full Changelog](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/compare/v0.1.0...1bcd878d4d9b734285f31dfda16fe240f9f24b7e))

### Bugs fixed

- Implement async persona shutdown [#87](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/87) ([@3coins](https://github.com/3coins), [@andrii-i](https://github.com/andrii-i), [@dlqqq](https://github.com/dlqqq))

### Contributors to this release

The following people contributed discussions, new ideas, code and documentation contributions, and review.
See [our definition of contributors](https://github-activity.readthedocs.io/en/latest/use/#how-does-this-tool-define-contributions-in-the-reports).

([GitHub contributors page for this release](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/graphs/contributors?from=2026-03-31&to=2026-04-03&type=c))

@3coins ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3A3coins+updated%3A2026-03-31..2026-04-03&type=Issues)) | @andrii-i ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Aandrii-i+updated%3A2026-03-31..2026-04-03&type=Issues)) | @dlqqq ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Adlqqq+updated%3A2026-03-31..2026-04-03&type=Issues))

## 0.1.0

([Full Changelog](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/compare/v0.0.9...187617059d19ad9f7d5180014fccdeadc79f500e))

### Enhancements made

- Add Goose ACP persona [#76](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/76) ([@andrii-i](https://github.com/andrii-i), [@dlqqq](https://github.com/dlqqq))
- Add Codex ACP persona [#75](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/75) ([@andrii-i](https://github.com/andrii-i), [@dlqqq](https://github.com/dlqqq))
- Add OpenCode ACP persona [#63](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/63) ([@andrii-i](https://github.com/andrii-i), [@dlqqq](https://github.com/dlqqq), [@srdas](https://github.com/srdas))

### Contributors to this release

The following people contributed discussions, new ideas, code and documentation contributions, and review.
See [our definition of contributors](https://github-activity.readthedocs.io/en/latest/use/#how-does-this-tool-define-contributions-in-the-reports).

([GitHub contributors page for this release](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/graphs/contributors?from=2026-03-26&to=2026-03-31&type=c))

@andrii-i ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Aandrii-i+updated%3A2026-03-26..2026-03-31&type=Issues)) | @dlqqq ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Adlqqq+updated%3A2026-03-26..2026-03-31&type=Issues)) | @srdas ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Asrdas+updated%3A2026-03-26..2026-03-31&type=Issues))

## 0.0.9

([Full Changelog](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/compare/v0.0.8...ef5f94de77b37d1f2ec75550da1dfea033288b45))

### Bugs fixed

- Pin `agent_client_protocol>=0.9.0,<0.10.0`, update renamed classes [#74](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/74) ([@andrii-i](https://github.com/andrii-i), [@dlqqq](https://github.com/dlqqq))
- Fix Gemini required version message [#70](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/70) ([@3coins](https://github.com/3coins), [@dlqqq](https://github.com/dlqqq))

### Contributors to this release

The following people contributed discussions, new ideas, code and documentation contributions, and review.
See [our definition of contributors](https://github-activity.readthedocs.io/en/latest/use/#how-does-this-tool-define-contributions-in-the-reports).

([GitHub contributors page for this release](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/graphs/contributors?from=2026-03-24&to=2026-03-26&type=c))

@3coins ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3A3coins+updated%3A2026-03-24..2026-03-26&type=Issues)) | @andrii-i ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Aandrii-i+updated%3A2026-03-24..2026-03-26&type=Issues)) | @dlqqq ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Adlqqq+updated%3A2026-03-24..2026-03-26&type=Issues))

## 0.0.8

([Full Changelog](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/compare/v0.0.7...b3d867df995221706759eb40352f23e6a1ce3a26))

### Enhancements made

- Upgrade and rename Claude persona, update README [#65](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/65) ([@dlqqq](https://github.com/dlqqq))
- Bump Gemini ACP version [#62](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/62) ([@srdas](https://github.com/srdas), [@dlqqq](https://github.com/dlqqq))
- Add Mistral Vibe ACP Persona [#55](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/55) ([@jtpio](https://github.com/jtpio), [@dlqqq](https://github.com/dlqqq))
- Emit events to Jupyter EventLogger [#51](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/51) ([@bhavana-nair](https://github.com/bhavana-nair), [@dlqqq](https://github.com/dlqqq), [@joshuatowner](https://github.com/joshuatowner))
- Disable diff file links before file is written, convert paths to relative [#50](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/50) ([@andrii-i](https://github.com/andrii-i), [@dlqqq](https://github.com/dlqqq), [@joshuatowner](https://github.com/joshuatowner))
- Add Gemini ACP Persona [#48](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/48) ([@srdas](https://github.com/srdas), [@dlqqq](https://github.com/dlqqq))
- Render tool calls inline in stream order [#47](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/47) ([@andrii-i](https://github.com/andrii-i), [@dlqqq](https://github.com/dlqqq))

### Bugs fixed

- Fix request_permission when agent skips tool_call start [#61](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/61) ([@dlqqq](https://github.com/dlqqq), [@andrii-i](https://github.com/andrii-i))

### Documentation improvements

- Update README with CLAUDE_CODE_EXECUTABLE info [#58](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/58) ([@vincentye38](https://github.com/vincentye38), [@dlqqq](https://github.com/dlqqq), [@jasongrout](https://github.com/jasongrout))

### Contributors to this release

The following people contributed discussions, new ideas, code and documentation contributions, and review.
See [our definition of contributors](https://github-activity.readthedocs.io/en/latest/use/#how-does-this-tool-define-contributions-in-the-reports).

([GitHub contributors page for this release](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/graphs/contributors?from=2026-03-10&to=2026-03-24&type=c))

@andrii-i ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Aandrii-i+updated%3A2026-03-10..2026-03-24&type=Issues)) | @bhavana-nair ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Abhavana-nair+updated%3A2026-03-10..2026-03-24&type=Issues)) | @dlqqq ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Adlqqq+updated%3A2026-03-10..2026-03-24&type=Issues)) | @jasongrout ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Ajasongrout+updated%3A2026-03-10..2026-03-24&type=Issues)) | @joshuatowner ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Ajoshuatowner+updated%3A2026-03-10..2026-03-24&type=Issues)) | @jtpio ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Ajtpio+updated%3A2026-03-10..2026-03-24&type=Issues)) | @srdas ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Asrdas+updated%3A2026-03-10..2026-03-24&type=Issues)) | @vincentye38 ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Avincentye38+updated%3A2026-03-10..2026-03-24&type=Issues))

## 0.0.7

([Full Changelog](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/compare/v0.0.6...3fd6353740aac4e32ff0c67a81a254333d9504e2))

### Enhancements made

- Show tool input before approving a tool call [#45](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/45) ([@andrii-i](https://github.com/andrii-i), [@dlqqq](https://github.com/dlqqq))
- Store and load existing ACP sessions in chats [#41](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/41) ([@dlqqq](https://github.com/dlqqq), [@andrii-i](https://github.com/andrii-i), [@knaresh](https://github.com/knaresh))
- Stop agent streaming in chat [#36](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/36) ([@bhavana-nair](https://github.com/bhavana-nair), [@andrii-i](https://github.com/andrii-i), [@dlqqq](https://github.com/dlqqq))
- Provide accurate Kiro login instructions in headless environments [#35](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/35) ([@joshuatowner](https://github.com/joshuatowner), [@dlqqq](https://github.com/dlqqq))
- fix: harden terminal manager against command parsing, security, and lifecycle issues [#25](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/25) ([@erkin98](https://github.com/erkin98), [@andrii-i](https://github.com/andrii-i), [@dlqqq](https://github.com/dlqqq))
- Forward file and notebook attachments to ACP agents [#24](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/24) ([@erkin98](https://github.com/erkin98), [@andrii-i](https://github.com/andrii-i), [@dlqqq](https://github.com/dlqqq))

### Contributors to this release

The following people contributed discussions, new ideas, code and documentation contributions, and review.
See [our definition of contributors](https://github-activity.readthedocs.io/en/latest/use/#how-does-this-tool-define-contributions-in-the-reports).

([GitHub contributors page for this release](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/graphs/contributors?from=2026-03-03&to=2026-03-10&type=c))

@andrii-i ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Aandrii-i+updated%3A2026-03-03..2026-03-10&type=Issues)) | @bhavana-nair ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Abhavana-nair+updated%3A2026-03-03..2026-03-10&type=Issues)) | @dlqqq ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Adlqqq+updated%3A2026-03-03..2026-03-10&type=Issues)) | @erkin98 ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Aerkin98+updated%3A2026-03-03..2026-03-10&type=Issues)) | @joshuatowner ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Ajoshuatowner+updated%3A2026-03-03..2026-03-10&type=Issues)) | @knaresh ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Aknaresh+updated%3A2026-03-03..2026-03-10&type=Issues))

## 0.0.6

([Full Changelog](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/compare/v0.0.5...86e6bad5b7df686621095936b66f93b0e6bfbcdb))

### Bugs fixed

- Raise stream buffer limit from 64 KiB to 50 MiB [#34](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/34) ([@bhavana-nair](https://github.com/bhavana-nair), [@dlqqq](https://github.com/dlqqq), [@joshuatowner](https://github.com/joshuatowner))

### Contributors to this release

The following people contributed discussions, new ideas, code and documentation contributions, and review.
See [our definition of contributors](https://github-activity.readthedocs.io/en/latest/use/#how-does-this-tool-define-contributions-in-the-reports).

([GitHub contributors page for this release](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/graphs/contributors?from=2026-03-03&to=2026-03-03&type=c))

@bhavana-nair ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Abhavana-nair+updated%3A2026-03-03..2026-03-03&type=Issues)) | @dlqqq ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Adlqqq+updated%3A2026-03-03..2026-03-03&type=Issues)) | @joshuatowner ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Ajoshuatowner+updated%3A2026-03-03..2026-03-03&type=Issues))

## 0.0.5

([Full Changelog](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/compare/v0.0.4...403584e0752e9a6076ef48435c6bedd75cd59835))

### Enhancements made

- Bump jupyterlab_chat to >=0.20.0 [#31](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/31) ([@dlqqq](https://github.com/dlqqq), [@andrii-i](https://github.com/andrii-i))
- Remove `TestAcpPersona` and unused examples folder [#27](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/27) ([@dlqqq](https://github.com/dlqqq), [@andrii-i](https://github.com/andrii-i))
- Implement authentication checks [#22](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/22) ([@dlqqq](https://github.com/dlqqq), [@andrii-i](https://github.com/andrii-i), [@joshuatowner](https://github.com/joshuatowner))
- Show diffs in the UI [#21](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/21) ([@andrii-i](https://github.com/andrii-i), [@dlqqq](https://github.com/dlqqq))
- Add tool call permission approval [#16](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/16) ([@bhavana-nair](https://github.com/bhavana-nair), [@andrii-i](https://github.com/andrii-i), [@dlqqq](https://github.com/dlqqq), [@joshuatowner](https://github.com/joshuatowner))

### Contributors to this release

The following people contributed discussions, new ideas, code and documentation contributions, and review.
See [our definition of contributors](https://github-activity.readthedocs.io/en/latest/use/#how-does-this-tool-define-contributions-in-the-reports).

([GitHub contributors page for this release](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/graphs/contributors?from=2026-02-24&to=2026-03-03&type=c))

@andrii-i ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Aandrii-i+updated%3A2026-02-24..2026-03-03&type=Issues)) | @bhavana-nair ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Abhavana-nair+updated%3A2026-02-24..2026-03-03&type=Issues)) | @dlqqq ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Adlqqq+updated%3A2026-02-24..2026-03-03&type=Issues)) | @joshuatowner ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Ajoshuatowner+updated%3A2026-02-24..2026-03-03&type=Issues))

## 0.0.4

([Full Changelog](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/compare/v0.0.3...62a7406ea5a1c850810f3670f825d4c1e5fefd87))

### Enhancements made

- Add MCP server support [#14](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/14) ([@dlqqq](https://github.com/dlqqq), [@andrii-i](https://github.com/andrii-i), [@joshuatowner](https://github.com/joshuatowner))

### Contributors to this release

The following people contributed discussions, new ideas, code and documentation contributions, and review.
See [our definition of contributors](https://github-activity.readthedocs.io/en/latest/use/#how-does-this-tool-define-contributions-in-the-reports).

([GitHub contributors page for this release](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/graphs/contributors?from=2026-02-23&to=2026-02-24&type=c))

@andrii-i ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Aandrii-i+updated%3A2026-02-23..2026-02-24&type=Issues)) | @dlqqq ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Adlqqq+updated%3A2026-02-23..2026-02-24&type=Issues)) | @joshuatowner ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Ajoshuatowner+updated%3A2026-02-23..2026-02-24&type=Issues))

## 0.0.3

([Full Changelog](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/compare/v0.0.2...6c64c6537e0108cf4938c63261669391b497bf6f))

### Enhancements made

- Tool call UI [#12](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/12) ([@andrii-i](https://github.com/andrii-i), [@dlqqq](https://github.com/dlqqq))

### Contributors to this release

The following people contributed discussions, new ideas, code and documentation contributions, and review.
See [our definition of contributors](https://github-activity.readthedocs.io/en/latest/use/#how-does-this-tool-define-contributions-in-the-reports).

([GitHub contributors page for this release](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/graphs/contributors?from=2026-02-06&to=2026-02-23&type=c))

@andrii-i ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Aandrii-i+updated%3A2026-02-06..2026-02-23&type=Issues)) | @dlqqq ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Adlqqq+updated%3A2026-02-06..2026-02-23&type=Issues))

## 0.0.2

([Full Changelog](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/compare/v0.0.1...bf58c5a7c42d20ec296b6424730b320c47330ce8))

### Enhancements made

- Add Kiro persona [#8](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/8) ([@dlqqq](https://github.com/dlqqq), [@JGuinegagne](https://github.com/JGuinegagne), [@andrii-i](https://github.com/andrii-i))

### Contributors to this release

The following people contributed discussions, new ideas, code and documentation contributions, and review.
See [our definition of contributors](https://github-activity.readthedocs.io/en/latest/use/#how-does-this-tool-define-contributions-in-the-reports).

([GitHub contributors page for this release](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/graphs/contributors?from=2026-02-04&to=2026-02-06&type=c))

@andrii-i ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Aandrii-i+updated%3A2026-02-04..2026-02-06&type=Issues)) | @dlqqq ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Adlqqq+updated%3A2026-02-04..2026-02-06&type=Issues)) | @JGuinegagne ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3AJGuinegagne+updated%3A2026-02-04..2026-02-06&type=Issues))

## 0.0.1

([Full Changelog](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/compare/3e03b57e67b7dd60510f05de64526c0d0cbf7a77...82c77e89a0785d42ffe73659a6fd925240445b3b))

### Enhancements made

- Fix CI and prepare 0.0.1 release [#3](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/3) ([@dlqqq](https://github.com/dlqqq))
- Implement ACP slash command suggestions [#1](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/1) ([@dlqqq](https://github.com/dlqqq))

### Other merged PRs

- Fix ACP connections being shared across personas [#2](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/pull/2) ([@srdas](https://github.com/srdas), [@dlqqq](https://github.com/dlqqq))

### Contributors to this release

The following people contributed discussions, new ideas, code and documentation contributions, and review.
See [our definition of contributors](https://github-activity.readthedocs.io/en/latest/use/#how-does-this-tool-define-contributions-in-the-reports).

([GitHub contributors page for this release](https://github.com/jupyter-ai-contrib/jupyter-ai-acp-client/graphs/contributors?from=2026-01-20&to=2026-02-04&type=c))

@dlqqq ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Adlqqq+updated%3A2026-01-20..2026-02-04&type=Issues)) | @srdas ([activity](https://github.com/search?q=repo%3Ajupyter-ai-contrib%2Fjupyter-ai-acp-client+involves%3Asrdas+updated%3A2026-01-20..2026-02-04&type=Issues))
