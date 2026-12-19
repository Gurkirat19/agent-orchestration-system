# Frontend attribution

This frontend is built with components from **React Bits**
(https://reactbits.dev), copied from the locally downloaded registry at
`~/workspace/your_files/downloads/react-bits` into
`src/components/reactbits/` and adapted only where noted:

| Component | Source in registry | Used for |
|---|---|---|
| Aurora | `src/content/Backgrounds/Aurora` | Animated WebGL background band behind the agent status row |
| SpotlightCard | `src/content/Components/SpotlightCard` | Agent status nodes and console panels (pointer spotlight) |
| AnimatedList | `src/content/Components/AnimatedList` | Live run trace timeline |
| ShinyText | `src/content/TextAnimations/ShinyText` | Animated heading accent |
| ClickSpark | `src/content/Animations/ClickSpark` | Click feedback across the console |

Adaptations: the Next.js `'use client'` directive was removed (Vite app);
props/colors are set from `src/App.jsx`; no component logic was rewritten.

## License

React Bits is licensed under **MIT + Commons Clause License Condition
v1.0** (Copyright (c) 2026 David Haz) — full text in
`LICENSE-react-bits.md` in this directory. In short: the components may be
used, copied and modified **as part of an application, website or
product** (including commercially), with the copyright and permission
notice included; they may **not** be sold, sublicensed or redistributed
as components themselves, alone, in a bundle, or as a ported version.
This project uses them as part of an application and does not
redistribute them standalone.
