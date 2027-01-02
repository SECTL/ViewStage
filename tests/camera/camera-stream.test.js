import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import { can_reuse_camera_stream, stream_track_info, stream_resolution } from '../../src/modules/camera/camera-stream.js';

function makeStream({ deviceId = 'cam-1', width = 1920, height = 1080, readyState = 'live' } = {}) {
    const settings = { deviceId, width, height };
    const track = {
        readyState,
        getSettings: () => ({ ...settings }),
    };
    return {
        getVideoTracks: () => [track],
        getTracks: () => [track],
    };
}

describe('摄像头流复用判定', () => {
    test('读取轨道实际设备 ID、分辨率与存活状态', () => {
        const stream = makeStream({ deviceId: 'cam-2', width: 3840, height: 2160 });
        assert.deepEqual(stream_track_info(stream), {
            track: stream.getVideoTracks()[0],
            deviceId: 'cam-2',
            live: true,
        });
        assert.deepEqual(stream_resolution(stream), { w: 3840, h: 2160 });
        assert.equal(stream_track_info(makeStream({ readyState: 'ended' })).live, false);
        assert.equal(stream_track_info(null).live, false);
        assert.equal(stream_resolution(null), null);
    });

    test('目标设备与当前流一致时直接复用', () => {
        assert.equal(can_reuse_camera_stream(makeStream({ deviceId: 'cam-1' }), 'cam-1'), true);
    });

    test('目标设备不同、轨道已结束或无设备 ID 时不复用', () => {
        assert.equal(can_reuse_camera_stream(makeStream({ deviceId: 'cam-1' }), 'cam-2'), false);
        assert.equal(can_reuse_camera_stream(makeStream({ readyState: 'ended' }), 'cam-1'), false);
        assert.equal(can_reuse_camera_stream(makeStream({ deviceId: null }), 'cam-1'), false);
        assert.equal(can_reuse_camera_stream(null, 'cam-1'), false);
    });

    test('未指定目标设备时任意存活流可复用', () => {
        assert.equal(can_reuse_camera_stream(makeStream(), null), true);
        assert.equal(can_reuse_camera_stream(makeStream({ readyState: 'ended' }), null), false);
    });
});
