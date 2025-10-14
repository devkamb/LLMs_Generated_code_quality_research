# Migration Notes for Frontend UI Refactor

This document summarizes the changes made during the frontend UI refactor.

## Class and Selector Changes

The refactor replaced the existing Tailwind CSS classes with a new design system based on CSS variables (exposed as Tailwind theme values). Most of the class names have changed.

If you have tests that rely on specific class names for selectors, they will likely need to be updated. It is recommended to use `data-testid` attributes for selectors in tests to avoid breakage from UI changes.

Here's a summary of the major changes:

*   **Colors:** The color palette has been updated. `bg-gray-900` is now `bg-bg`, `text-white` is now `text-text`, etc. Refer to `tailwind.config.js` for the new color names.
*   **Layout:** The layout has been rebuilt using a 12-column grid system.
*   **Components:** The old monolithic page components have been broken down into smaller, reusable components like `Panel`, `CopyButton`, etc.

## Dark Mode

The new UI is dark by default. The theme colors are defined in `tailwind.config.js` and can be customized there.

## How to Toggle Dark Mode Tokens

Currently, the theme is hardcoded to the dark theme. To implement a theme toggle, you would need to:

1.  Add a new set of color tokens for the light theme in `tailwind.config.js`.
2.  Create a mechanism to switch between the themes, for example, by adding a class to the `<html>` or `<body>` element.
3.  Update the Tailwind config to use the appropriate colors based on the theme class.
