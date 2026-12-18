# LumaViewPro -- Plugin API levels

The level a host answers in `session.plugin_api_level`, and what each level
holds: how a plugin checks it is the plugin tutorial's
[The plugin API level](plugin-tutorial.md#the-plugin-api-level).

| Level | Holds |
|---|---|
| levels 1 to 330 | 1 to 329: the 4.0 betas before the API froze. 330 is the frozen API, everything the [API reference](api-reference.md) lists; a plugin built on it asks for 330. |

Each level after 330 is a row of the [changelog](api-changelog.md), with
what it changed.
