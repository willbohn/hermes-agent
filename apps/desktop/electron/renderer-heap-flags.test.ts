// #77311: the renderer heap ceiling knob (`desktop.renderer_max_old_space_mb`)
// and `desktop.electron_flags` must reach app.commandLine on packaged launches
// that never go through the `hermes desktop` launcher.
import { describe, expect, it, vi } from 'vitest'

import { planLaunchSwitches, readDesktopLaunchConfig } from './renderer-heap-flags'

describe('renderer heap flags', () => {
  it('reads both launch keys from config.yaml and plans a well-formed js-flags switch', () => {
    const cfg = readDesktopLaunchConfig(
      [
        'model:',
        '  default: x',
        'desktop:',
        '  font_family: ""',
        '  electron_flags:',
        '    - --ozone-platform=x11',
        '    - "--js-flags=--expose-gc"',
        '  renderer_max_old_space_mb: 2048  # ceiling',
        'terminal:',
        '  electron_flags: [--not-desktop]'
      ].join('\n')
    )

    expect(cfg).toEqual({
      electronFlags: ['--ozone-platform=x11', '--js-flags=--expose-gc'],
      rendererMaxOldSpaceMb: 2048
    })
    expect(planLaunchSwitches(cfg)).toEqual([
      { name: 'ozone-platform', value: 'x11' },
      { name: 'js-flags', value: '--expose-gc --max-old-space-size=2048' }
    ])
    // Default 0 = Chromium's own heap limit, nothing applied.
    expect(planLaunchSwitches(readDesktopLaunchConfig('desktop:\n  renderer_max_old_space_mb: 0\n'))).toEqual([])
  })

  it('merges with a js-flags switch already on argv instead of overwriting it', () => {
    const cfg = readDesktopLaunchConfig(
      'desktop:\n  electron_flags: [--disable-gpu]\n  renderer_max_old_space_mb: 1536\n'
    )

    const planned = planLaunchSwitches(cfg, ['/app/hermes', '--js-flags=--expose-gc', '--disable-gpu'])

    // --disable-gpu is already on the launcher's argv: not re-applied.
    expect(planned).toEqual([{ name: 'js-flags', value: '--expose-gc --max-old-space-size=1536' }])

    // Space-separated is the same switch: the argv value must reach the merge
    // (and win the ceiling) rather than being scanned as a switch of its own.
    expect(planLaunchSwitches(cfg, ['/app/hermes', '--js-flags', '--max-old-space-size=4096'])).toEqual([
      { name: 'disable-gpu' },
      { name: 'js-flags', value: '--max-old-space-size=4096' }
    ])
  })

  it('reads the renderer_accessibility opt-out for packaged launches (#118271)', () => {
    expect(readDesktopLaunchConfig('desktop:\n  renderer_accessibility: false\n').rendererAccessibility).toBe(false)
    expect(readDesktopLaunchConfig('desktop:\n  renderer_accessibility: "off"  # perf\n').rendererAccessibility).toBe(
      false
    )
    expect(readDesktopLaunchConfig('desktop:\n  renderer_accessibility: true\n').rendererAccessibility).toBe(true)
    // Bare `0` is the string '0' to this reader (no YAML parser), but the
    // unquoted form a user actually writes must opt out like the quoted one.
    expect(readDesktopLaunchConfig('desktop:\n  renderer_accessibility: 0\n').rendererAccessibility).toBe(false)
    // `disabled`/`enabled` mirror the launcher's word list so both launch
    // paths accept the same vocabulary (#118271 review).
    expect(readDesktopLaunchConfig('desktop:\n  renderer_accessibility: disabled\n').rendererAccessibility).toBe(false)
    expect(readDesktopLaunchConfig('desktop:\n  renderer_accessibility: "Disabled"\n').rendererAccessibility).toBe(
      false
    )
    expect(readDesktopLaunchConfig('desktop:\n  renderer_accessibility: enabled\n').rendererAccessibility).toBe(true)
    // Absent or unreadable: unset, so the app keeps its own default.
    expect(readDesktopLaunchConfig('desktop:\n  font_family: ""\n').rendererAccessibility).toBeUndefined()
    expect(readDesktopLaunchConfig('desktop:\n  renderer_accessibility: maybe\n').rendererAccessibility).toBeUndefined()
    // desktop.ozone_platform_hint (#170723): only x11/wayland, last value wins, scoped to desktop:.
    expect(readDesktopLaunchConfig('desktop:\n  ozone_platform_hint: x11\n').ozonePlatformHint).toBe('x11')
    expect(readDesktopLaunchConfig('desktop:\n  ozone_platform_hint: "Wayland"  # native\n').ozonePlatformHint).toBe(
      'wayland'
    )
    expect(
      readDesktopLaunchConfig('desktop:\n  ozone_platform_hint: x11\n  ozone_platform_hint: auto\n').ozonePlatformHint
    ).toBeUndefined()
    expect(readDesktopLaunchConfig('terminal:\n  ozone_platform_hint: x11\n').ozonePlatformHint).toBeUndefined()
  })

  it('warns once when a desktop block names the keys in an indentation it cannot read', () => {
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined)

    // Valid YAML, unsupported subset (four-space keys / two-space list items).
    expect(readDesktopLaunchConfig('desktop:\n    renderer_max_old_space_mb: 2048\n')).toEqual({
      electronFlags: [],
      rendererMaxOldSpaceMb: 0
    })
    expect(warn).toHaveBeenCalledTimes(1)

    // A desktop block that never mentions them is not a misconfiguration.
    readDesktopLaunchConfig('desktop:\n  font_family: ""\n')
    expect(warn).toHaveBeenCalledTimes(1)

    // Four-space ozone_platform_hint warns naming only that key, while valid two-space forms
    // (including default empty electron_flags and renderer_max_old_space_mb: 0) do not warn.
    expect(readDesktopLaunchConfig('desktop:\n    ozone_platform_hint: x11\n').ozonePlatformHint).toBeUndefined()
    expect(warn).toHaveBeenCalledTimes(2)
    expect(warn.mock.calls[1]?.[0]).toContain('desktop.ozone_platform_hint was ignored')
    expect(warn.mock.calls[1]?.[0]).not.toContain('electron_flags')
    expect(readDesktopLaunchConfig('desktop:\n  ozone_platform_hint: x11\n').ozonePlatformHint).toBe('x11')
    expect(readDesktopLaunchConfig('desktop:\n  ozone_platform_hint: auto\n').ozonePlatformHint).toBeUndefined()
    expect(
      readDesktopLaunchConfig(
        'desktop:\n  electron_flags: []\n  renderer_max_old_space_mb: 0\n  ozone_platform_hint: x11\n'
      )
    ).toEqual({ electronFlags: [], rendererMaxOldSpaceMb: 0, ozonePlatformHint: 'x11' })
    expect(warn).toHaveBeenCalledTimes(2)

    // Two-space, repeated-tab, and mixed tab+space indentations all warn about the right key.
    expect(readDesktopLaunchConfig('desktop:\n  electron_flags:\n  - --disable-gpu\n').electronFlags).toEqual([])
    expect(warn).toHaveBeenCalledTimes(3)
    expect(warn.mock.calls[2]?.[0]).toContain('desktop.electron_flags was ignored')
    expect(readDesktopLaunchConfig('desktop:\n\t\tozone_platform_hint: x11\n').ozonePlatformHint).toBeUndefined()
    expect(warn).toHaveBeenCalledTimes(4)
    expect(warn.mock.calls[3]?.[0]).toContain('desktop.ozone_platform_hint was ignored')
    expect(readDesktopLaunchConfig('desktop:\n  electron_flags:\n\t  - --foo\n').electronFlags).toEqual([])
    expect(warn).toHaveBeenCalledTimes(5)
    expect(warn.mock.calls[4]?.[0]).toContain('desktop.electron_flags was ignored')

    // Nested block scalars or nested mappings (with or without comments) do not trigger a false warning,
    // and comments inside desktop: or before electron_flags list items do not break parsing.
    expect(
      readDesktopLaunchConfig(
        [
          'desktop:',
          '# column-zero comment inside desktop block',
          '  electron_flags: # platform',
          '    # standalone comment before list item',
          '    - --ozone-platform=wayland # trailing comment',
          '    - "--user-agent=Hermes #1" # double-quoted hash',
          "    - '--user-agent=Hermes #2' # single-quoted hash",
          '    - --foo=bar#baz # unspaced hash',
          '  ozone_platform_hint: x11',
          '  note: |',
          '    ozone_platform_hint: wayland',
          '  extra: # metadata',
          '  # comment before nested key',
          '    ozone_platform_hint: wayland',
          '    renderer_max_old_space_mb: 2048'
        ].join('\n')
      )
    ).toEqual({
      electronFlags: ['--ozone-platform=wayland', '--user-agent=Hermes #1', '--user-agent=Hermes #2', '--foo=bar#baz'],
      rendererMaxOldSpaceMb: 0,
      ozonePlatformHint: 'x11'
    })
    expect(warn).toHaveBeenCalledTimes(5)

    warn.mockRestore()
  })

  it('#103288: reads desktop.ssh_path as plain, single-quoted, and YAML double-quoted scalars', () => {
    const read = (value: string) =>
      readDesktopLaunchConfig(['desktop:', `  ssh_path: ${value}`, 'terminal:', '  ssh_path: nope'].join('\n')).sshPath

    expect(read('C:\\Program Files\\Git\\usr\\bin\\ssh.exe')).toBe('C:\\Program Files\\Git\\usr\\bin\\ssh.exe')
    expect(read("'C:\\Git\\usr\\bin\\ssh.exe'  # Git's client")).toBe('C:\\Git\\usr\\bin\\ssh.exe')
    expect(read('"C:\\\\Git\\\\usr\\\\bin\\\\ssh.exe"')).toBe('C:\\Git\\usr\\bin\\ssh.exe')
    expect(read('""')).toBeUndefined()
    expect(readDesktopLaunchConfig('terminal:\n  ssh_path: C:\\x.exe').sshPath).toBeUndefined()
  })
})
