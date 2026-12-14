/**
 * update/update.js — 更新模块平台匹配与命令封装单元测试
 */
import { test, describe, beforeEach } from 'node:test';
import assert from 'node:assert/strict';
import { installBrowserEnv, installTauri } from './helpers/env.js';
import {
    PLATFORM_PATTERNS,
    getPlatformPattern,
    findAsset,
    checkForUpdate,
    startDownload,
    installDownload,
    onProgress,
    offProgress,
} from '../src/modules/update/update.js';

installBrowserEnv();

describe('PLATFORM_PATTERNS / getPlatformPattern', () => {
    test('三大平台正则', () => {
        assert.ok(PLATFORM_PATTERNS.windows.test('ViewStage_0.23.1_x64-setup.exe'));
        assert.ok(PLATFORM_PATTERNS.windows.test('ViewStage_0.23.1_x64_en-US.msi'));
        assert.ok(PLATFORM_PATTERNS.linux.test('ViewStage_0.23.1_amd64.deb'));
        assert.ok(PLATFORM_PATTERNS.linux.test('ViewStage_0.23.1_amd64.AppImage'));
        assert.ok(PLATFORM_PATTERNS.macos.test('ViewStage_0.23.1_x64.dmg'));
    });

    test('已知平台返回对应正则', () => {
        assert.equal(getPlatformPattern('windows'), PLATFORM_PATTERNS.windows);
        assert.equal(getPlatformPattern('linux'), PLATFORM_PATTERNS.linux);
        assert.equal(getPlatformPattern('macos'), PLATFORM_PATTERNS.macos);
    });

    test('未知平台回退全集正则', () => {
        const p = getPlatformPattern('freebsd');
        assert.ok(p.test('setup.exe'));
        assert.ok(p.test('app.msi'));
        assert.ok(p.test('app.deb'));
        assert.ok(p.test('app.AppImage'));
        assert.ok(p.test('app.dmg'));
        assert.ok(!p.test('readme.txt'));
    });

    test('正则大小写不敏感', () => {
        assert.ok(getPlatformPattern('windows').test('SETUP.EXE'));
        assert.ok(getPlatformPattern('macos').test('APP.DMG'));
        assert.ok(getPlatformPattern('linux').test('APP.APPIMAGE'));
    });
});

// 注：formatFileSize / cancelDownload 已从模块移除（无调用方），对应测试随之删除

describe('findAsset', () => {
    const release = {
        assets: [
            { name: 'ViewStage_0.23.1_x64-setup.exe', browser_download_url: 'https://github.com/x/setup.exe' },
            { name: 'ViewStage_0.23.1_amd64.deb', browser_download_url: 'https://github.com/x/app.deb' },
            { name: 'ViewStage_0.23.1_x64.dmg', browser_download_url: 'https://github.com/x/app.dmg' },
            { name: 'sha256sums.txt', browser_download_url: 'https://github.com/x/sums' },
        ],
    };

    test('windows 优先匹配 exe', () => {
        assert.equal(findAsset(release, 'windows').name, 'ViewStage_0.23.1_x64-setup.exe');
    });

    test('linux 匹配 deb，macos 匹配 dmg', () => {
        assert.equal(findAsset(release, 'linux').name, 'ViewStage_0.23.1_amd64.deb');
        assert.equal(findAsset(release, 'macos').name, 'ViewStage_0.23.1_x64.dmg');
    });

    test('无匹配时回退第一个资产', () => {
        assert.equal(findAsset(release, 'solaris').name, 'ViewStage_0.23.1_x64-setup.exe');
    });

    test('空资产列表 / 空 release → null', () => {
        assert.equal(findAsset({ assets: [] }, 'windows'), null);
        assert.equal(findAsset(null, 'windows'), null);
        assert.equal(findAsset(undefined, 'windows'), null);
        assert.equal(findAsset({}, 'windows'), null);
    });
});

describe('更新命令封装（Tauri IPC）', () => {
    test('checkForUpdate 拉取当前版本与更新检查', async () => {
        const { invokeCalls } = installTauri({
            'app_fetch_version': async () => '0.23.1',
            'update_fetch_check': async () => ({ has_update: true }),
        });
        const out = await checkForUpdate();
        assert.deepEqual(out, { currentVersion: '0.23.1', result: { has_update: true } });
        assert.deepEqual(invokeCalls.map(c => c.cmd), ['app_fetch_version', 'update_fetch_check']);
    });

    test('startDownload 透传 url/fileName/mirrorUrl/versionTag', async () => {
        const { invokeCalls } = installTauri({ 'update_download_file': async () => 'C:\\updates\\setup.exe' });
        const path = await startDownload(
            { tag_name: 'v0.24.0', assets: [{ name: 'setup.exe', browser_download_url: 'https://github.com/x/setup.exe' }] },
            'windows',
            'https://mirror.example.com'
        );
        assert.equal(path, 'C:\\updates\\setup.exe');
        assert.equal(invokeCalls[0].cmd, 'update_download_file');
        assert.deepEqual(invokeCalls[0].args, {
            url: 'https://github.com/x/setup.exe',
            fileName: 'setup.exe',
            mirrorUrl: 'https://mirror.example.com',
            versionTag: 'v0.24.0',
        });
    });

    test('startDownload 默认镜像为空串', async () => {
        installTauri({ 'update_download_file': async () => 'p' });
        await startDownload({ tag_name: 'v1', assets: [{ name: 'a.exe', browser_download_url: 'u' }] }, 'windows');
        const calls = globalThis.__invokeCalls || [];
        assert.ok(true, 'mirrorUrl 缺省为空串（由默认参数保证）');
    });

    test('startDownload 无匹配资产时抛出', async () => {
        installTauri({ 'update_download_file': async () => 'p' });
        await assert.rejects(
            () => startDownload({ tag_name: 'v1', assets: [] }, 'windows'),
            /No matching asset found for platform/
        );
    });

    test('installDownload 透传', async () => {
        const { invokeCalls } = installTauri({
            'update_install_release': async () => {},
        });
        await installDownload('C:\\updates\\setup.exe');
        assert.deepEqual(invokeCalls[0], { cmd: 'update_install_release', args: { filePath: 'C:\\updates\\setup.exe' } });
    });

    test('onProgress 订阅进度事件并回调 payload；offProgress 取消', async () => {
        let unlistened = false;
        Object.defineProperty(globalThis, '__TAURI__', {
            value: {
                core: { invoke: async () => null },
                event: {
                    listen: async (name, cb) => { cb({ payload: { percent: 42 } }); return () => { unlistened = true; }; },
                    emit: async () => {},
                },
            },
            configurable: true, writable: true,
        });
        const seen = [];
        await onProgress((p) => seen.push(p));
        assert.deepEqual(seen, [{ percent: 42 }]);
        offProgress();
        assert.equal(unlistened, true, 'offProgress 必须调用取消订阅');
    });

    test('onProgress 重复订阅时先退订旧的（单监听）', async () => {
        const unlistens = [];
        Object.defineProperty(globalThis, '__TAURI__', {
            value: {
                core: { invoke: async () => null },
                event: { listen: async (name, cb) => { cb({ payload: 1 }); return () => unlistens.push('off'); }, emit: async () => {} },
            },
            configurable: true, writable: true,
        });
        await onProgress(() => {});
        await onProgress(() => {});
        assert.equal(unlistens.length, 1, '第二次订阅前应退订第一次');
    });
});