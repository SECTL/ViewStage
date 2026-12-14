/**
 * telemetry/telemetry-geo-translate.js — 地理名称中文化单元测试（纯函数）
 * 所有期望值均对照真实查表结果（COUNTRY_MAP / PROVINCE_MAP / CITY_MAP）。
 */
import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import { translateRegion, translateGeo } from '../src/modules/telemetry/telemetry-geo-translate.js';

describe('translateRegion — 国家（COUNTRY_MAP）', () => {
    test('常见国家映射为中文', () => {
        assert.equal(translateRegion('China', 'country'), '中国');
        assert.equal(translateRegion('United States', 'country'), '美国');
        assert.equal(translateRegion('Japan', 'country'), '日本');
        assert.equal(translateRegion('Germany', 'country'), '德国');
        assert.equal(translateRegion('France', 'country'), '法国');
        assert.equal(translateRegion('Russia', 'country'), '俄罗斯');
    });

    test('空值返回"未知"', () => {
        assert.equal(translateRegion('', 'country'), '未知');
        assert.equal(translateRegion(null, 'country'), '未知');
        assert.equal(translateRegion(undefined, 'country'), '未知');
    });

    test('未登记的国家名原样返回', () => {
        assert.equal(translateRegion('Atlantis', 'country'), 'Atlantis');
        assert.equal(translateRegion('Korea, Republic of', 'country'), 'Korea, Republic of');
    });

    test('国家表不含省份键（表间隔离）', () => {
        assert.equal(translateRegion('Guangdong', 'country'), 'Guangdong');
        assert.equal(translateRegion('Shenzhen', 'country'), 'Shenzhen');
    });
});

describe('translateRegion — 省份（PROVINCE_MAP）', () => {
    test('中国省级行政区映射（无"省/市"后缀，与表一致）', () => {
        assert.equal(translateRegion('Guangdong', 'province'), '广东');
        assert.equal(translateRegion('Zhejiang', 'province'), '浙江');
        assert.equal(translateRegion('Beijing', 'province'), '北京');
        assert.equal(translateRegion('Taiwan', 'province'), '台湾');
        assert.equal(translateRegion('Hong Kong', 'province'), '香港');
        assert.equal(translateRegion('Macau', 'province'), '澳门');
    });

    test('未登记省份原样返回', () => {
        assert.equal(translateRegion('Middle Earth', 'province'), 'Middle Earth');
    });
});

describe('translateRegion — 城市（CITY_MAP）', () => {
    test('主要城市映射（无"市"后缀，与表一致）', () => {
        assert.equal(translateRegion('Shenzhen', 'city'), '深圳');
        assert.equal(translateRegion('Shanghai', 'city'), '上海');
        assert.equal(translateRegion('Hangzhou', 'city'), '杭州');
        assert.equal(translateRegion('Ningbo', 'city'), '宁波');
    });

    test('已登记重名行为：表中后定义者生效（Taizhou→泰州、Suzhou→宿州）', () => {
        // 对象字面量重复键以最后一次定义为准 —— 锁定当前查表行为
        assert.equal(translateRegion('Taizhou', 'city'), '泰州');
        assert.equal(translateRegion('Suzhou', 'city'), '宿州');
    });

    test('未知 type 落入城市表（默认分支）', () => {
        assert.equal(translateRegion('Shenzhen', 'whatever'), '深圳');
        assert.equal(translateRegion('Shenzhen', ''), '深圳');
        assert.equal(translateRegion('China', 'whatever'), 'China', '国家名不在城市表 → 原样');
    });

    test('正确 type 名不会走错表', () => {
        assert.equal(translateRegion('Guangdong', 'city'), 'Guangdong', '省份键不在城市表');
        assert.equal(translateRegion('China', 'province'), 'China', '国家键不在省份表');
    });

    test('已翻译的中文值原样返回（幂等）', () => {
        assert.equal(translateRegion('深圳', 'city'), '深圳');
        assert.equal(translateRegion('中国', 'country'), '中国');
    });

    test('部分海外城市需英文原名', () => {
        assert.equal(translateRegion('Tokyo', 'city'), 'Tokyo', '未登记 → 原样');
    });
});

describe('translateGeo', () => {
    test('完整字段全部翻译', () => {
        const geo = translateGeo({
            ip: '1.2.3.4',
            country_name: 'China',
            region: 'Guangdong',
            city: 'Shenzhen',
            district: 'Nanshan',
        });
        assert.deepEqual(geo, {
            ip: '1.2.3.4',
            country_name: '中国',
            region: '广东',
            city: '深圳',
            district: 'Nanshan', // district 未登记 → 原样
        });
    });

    test('ip 不透译，缺失字段为"未知"', () => {
        const geo = translateGeo({ ip: null, country_name: null, region: null, city: null, district: null });
        assert.equal(geo.ip, null);
        assert.equal(geo.country_name, '未知');
        assert.equal(geo.region, '未知');
        assert.equal(geo.city, '未知');
        assert.equal(geo.district, '未知');
    });

    test('district 缺省时回退到已翻译的 city', () => {
        const geo = translateGeo({ ip: '1.1.1.1', country_name: 'China', region: 'Guangdong', city: 'Shenzhen' });
        assert.equal(geo.city, '深圳');
        assert.equal(geo.district, '深圳');
    });

    test('district 已登记时正常翻译', () => {
        // 表中已登记的区县级名称（如 Chaoyang）
        const geo = translateGeo({ ip: '1.1.1.1', country_name: 'China', region: 'Beijing', city: 'Beijing', district: 'Chaoyang' });
        assert.equal(geo.district, '朝阳');
    });

    test('输入 null / undefined 返回 null', () => {
        assert.equal(translateGeo(null), null);
        assert.equal(translateGeo(undefined), null);
    });

    test('始终返回全部 5 个键（消费者依赖固定结构）', () => {
        const geo = translateGeo({});
        assert.deepEqual(Object.keys(geo).sort(), ['city', 'country_name', 'district', 'ip', 'region']);
    });

    test('已中文的缓存值二次翻译不变（缓存回读幂等）', () => {
        const once = translateGeo({ country_name: 'China', region: 'Guangdong', city: 'Shenzhen', ip: '1.2.3.4' });
        const twice = translateGeo({ ...once, district: once.city });
        assert.equal(twice.country_name, '中国');
        assert.equal(twice.region, '广东');
        assert.equal(twice.city, '深圳');
    });
});