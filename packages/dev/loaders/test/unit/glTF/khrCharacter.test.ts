import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { NullEngine } from "core/Engines/nullEngine";
import { Scene } from "core/scene";
import { GLTFFileLoader, type IGLTFLoaderData } from "loaders/glTF/glTFFileLoader.pure";
import { AccessorType, type IGLTF } from "babylonjs-gltf2interface";
import "loaders/glTF/2.0/glTFLoader";
import { KHR_character_expression } from "loaders/glTF/2.0/Extensions/KHR_character";
import {
    AggregateCharacterExpressionAdditive,
    ComposeCharacterExpressionRotation,
    ComputeCharacterExpressionMapping,
    ComputeCharacterExpressionSuppression,
} from "loaders/glTF/2.0/Extensions/characterExpressionEvaluator";

describe("KHR_character expression evaluator", () => {
    it("maps inputs as in the KHR_character_expression_mapping example", () => {
        const mapped = ComputeCharacterExpressionMapping(
            {
                happy: [
                    { source: 0, name: "happy_for_14", weight: 0.8 },
                    { source: 1, weight: 0.8 },
                ],
                relaxed: [{ source: 0, weight: 0.2 }],
                aa: [{ source: 2, weight: 1.0 }],
            },
            { happy: 0.5, relaxed: 0.25, aa: 0.25 },
            3
        );
        expect(mapped[0]).toBeCloseTo(0.45);
        expect(mapped[1]).toBeCloseTo(0.4);
        expect(mapped[2]).toBeCloseTo(0.25);
    });

    it("suppresses as in the KHR_character_expression_suppression example", () => {
        const suppressions = [
            { source: 1, target: 0, type: "blend", amount: 0.5 },
            { source: 2, target: 0, type: "block", amount: 1.0, threshold: 0.2 },
        ];
        expect(ComputeCharacterExpressionSuppression([1, 0.5, 0.1], suppressions)[0]).toBeCloseTo(0.75);
        expect(ComputeCharacterExpressionSuppression([1, 0.5, 0.6], suppressions)[0]).toBe(0);
    });

    it("ignores an unrecognized custom suppression type", () => {
        expect(ComputeCharacterExpressionSuppression([1, 1], [{ source: 1, target: 0, type: "ACME_expression_suppression_curve" }])[0]).toBe(1);
    });

    it("accumulates additive contributions relative to their neutral samples", () => {
        const result = AggregateCharacterExpressionAdditive(
            [0.5],
            [
                { sample: [0.75], neutral: [0.5] },
                { sample: [0.625], neutral: [0.5] },
            ]
        );
        expect(result[0]).toBeCloseTo(0.875);
    });

    it("does not wrap texture-transform rotation angles", () => {
        const result = AggregateCharacterExpressionAdditive([0], [{ sample: [6 * Math.PI], neutral: [2 * Math.PI] }]);
        expect(result[0]).toBeCloseTo(4 * Math.PI);
    });

    it("composes rotation deltas", () => {
        const half = (10 * Math.PI) / 360;
        const tenDegrees = [0, 0, Math.sin(half), Math.cos(half)];
        const identity = [0, 0, 0, 1];
        const result = ComposeCharacterExpressionRotation(identity, [
            { sample: tenDegrees, neutral: identity },
            { sample: tenDegrees, neutral: identity },
        ]);
        const angle = 2 * Math.atan2(result[2], result[3]);
        expect((angle * 180) / Math.PI).toBeCloseTo(20);
    });
});

describe("KHR_character glTF loading", () => {
    let engine: NullEngine;
    let scene: Scene;

    beforeEach(() => {
        engine = new NullEngine();
        scene = new Scene(engine);
    });

    afterEach(() => {
        scene.dispose();
        engine.dispose();
    });

    function createAsset(): IGLTF {
        const positions = [0, 0, 0, 1, 0, 0, 0, 1, 0];
        const target0 = [0, 0, 1, 0, 0, 1, 0, 0, 1];
        const target1 = [1, 0, 0, 1, 0, 0, 1, 0, 0];
        const times = [0, 1];
        const weights = [0, 0, 1, 0.5];
        const translations = [0, 0, 0, 0, 2, 0];
        const floats = [...positions, ...target0, ...target1, ...times, ...weights, ...translations];
        const bytes = new Uint8Array(new Float32Array(floats).buffer);
        const binary = Array.from(bytes, (byte) => String.fromCharCode(byte)).join("");
        const views: number[][] = [positions, target0, target1, times, weights, translations];
        let offset = 0;
        const bufferViews = views.map((view) => {
            const bufferView = { buffer: 0, byteOffset: offset, byteLength: view.length * 4 };
            offset += view.length * 4;
            return bufferView;
        });

        return {
            asset: { version: "2.0" },
            extensionsUsed: ["KHR_character", "KHR_character_expression", "KHR_character_expression_morphtarget", "KHR_character_expression_joint"],
            extensionsRequired: ["KHR_character_expression", "KHR_character_expression_morphtarget", "KHR_character_expression_joint"],
            extensions: {
                KHR_character: {},
                KHR_character_expression: {
                    expressions: [
                        { name: "smile", animation: 0, extensions: { KHR_character_expression_morphtarget: { channels: [0] } } },
                        { name: "raise", animation: 1, extensions: { KHR_character_expression_joint: { channels: [0] } } },
                    ],
                },
            },
            scene: 0,
            scenes: [{ nodes: [2] }],
            nodes: [
                { name: "face", mesh: 0 },
                { name: "head", translation: [1, 0, 0] },
                { name: "character", children: [0, 1] },
            ],
            meshes: [{ primitives: [{ attributes: { POSITION: 0 }, targets: [{ POSITION: 1 }, { POSITION: 2 }] }], weights: [0, 0] }],
            animations: [
                { name: "smile", samplers: [{ input: 3, output: 4 }], channels: [{ sampler: 0, target: { node: 0, path: "weights" } }] },
                { name: "raise", samplers: [{ input: 3, output: 5 }], channels: [{ sampler: 0, target: { node: 1, path: "translation" } }] },
            ],
            accessors: [
                { bufferView: 0, componentType: 5126, count: 3, type: AccessorType.VEC3, min: [0, 0, 0], max: [1, 1, 0] },
                { bufferView: 1, componentType: 5126, count: 3, type: AccessorType.VEC3 },
                { bufferView: 2, componentType: 5126, count: 3, type: AccessorType.VEC3 },
                { bufferView: 3, componentType: 5126, count: 2, type: AccessorType.SCALAR, min: [0], max: [1] },
                { bufferView: 4, componentType: 5126, count: 4, type: AccessorType.SCALAR },
                { bufferView: 5, componentType: 5126, count: 2, type: AccessorType.VEC3 },
            ],
            bufferViews,
            buffers: [{ byteLength: bytes.length, uri: `data:application/octet-stream;base64,${btoa(binary)}` }],
        } as IGLTF;
    }

    it("loads a required expression asset and drives morph weights and joint translation", async () => {
        const loader = new GLTFFileLoader();
        const data = (await loader.directLoad(scene, JSON.stringify(createAsset()))) as IGLTFLoaderData;
        const result = await loader.importMeshAsync(null, scene, data, "");
        await new Promise((resolve) => setTimeout(resolve, 10));

        expect(result.animationGroups.length).toBe(2);
        for (const group of result.animationGroups) {
            expect(group.isPlaying).toBeFalsy();
        }

        const controller = KHR_character_expression.GetController(result.meshes[0])!;
        expect(controller).not.toBeNull();
        expect(controller.expressionNames).toEqual(["smile", "raise"]);
        expect(controller.durations).toEqual([1, 1]);

        const face = result.meshes.find((mesh) => mesh.morphTargetManager)!;
        const head = scene.getTransformNodeByName("head")!;

        controller.setDriver("smile", 0.5);
        controller.setDriver("raise", 1);
        controller.update();
        expect(face.morphTargetManager!.getTarget(0).influence).toBeCloseTo(0.5);
        expect(face.morphTargetManager!.getTarget(1).influence).toBeCloseTo(0.25);
        expect(head.position.x).toBeCloseTo(1);
        expect(head.position.y).toBeCloseTo(2);
        expect(head.position.z).toBeCloseTo(0);

        controller.setDriver("smile", 0);
        controller.setDriver("raise", 0);
        controller.update();
        expect(face.morphTargetManager!.getTarget(0).influence).toBe(0);
        expect(face.morphTargetManager!.getTarget(1).influence).toBe(0);
        expect(head.position.asArray()).toEqual([1, 0, 0]);
    });

    function createWeightsAsset(elementFirst: boolean): IGLTF {
        const positions = [0, 0, 0, 1, 0, 0, 0, 1, 0];
        const target = [0, 0, 1, 0, 0, 1, 0, 0, 1];
        const times = [0, 1];
        const whole = [0, 0, 0, 0.25, 0, -0.25];
        const element = [0, 0.25];
        const views: number[][] = [positions, target, times, whole, element];
        const bytes = new Uint8Array(new Float32Array(views.flat()).buffer);
        const binary = Array.from(bytes, (byte) => String.fromCharCode(byte)).join("");
        let offset = 0;
        const bufferViews = views.map((view) => {
            const bufferView = { buffer: 0, byteOffset: offset, byteLength: view.length * 4 };
            offset += view.length * 4;
            return bufferView;
        });
        const expressions = [
            { name: "whole", animation: 0, extensions: { KHR_character_expression_morphtarget: { channels: [0] } } },
            { name: "element", animation: 1, extensions: { KHR_character_expression_morphtarget: { channels: [0] } } },
        ];

        return {
            asset: { version: "2.0" },
            extensionsUsed: ["KHR_character", "KHR_character_expression", "KHR_character_expression_morphtarget", "KHR_animation_pointer"],
            extensions: {
                KHR_character: {},
                KHR_character_expression: { expressions: elementFirst ? expressions.reverse() : expressions },
            },
            scene: 0,
            scenes: [{ nodes: [0] }],
            nodes: [{ name: "face", mesh: 0, weights: [0.25, 0.5, 0.75] }],
            meshes: [{ primitives: [{ attributes: { POSITION: 0 }, targets: [{ POSITION: 1 }, { POSITION: 1 }, { POSITION: 1 }] }] }],
            animations: [
                { samplers: [{ input: 2, output: 3 }], channels: [{ sampler: 0, target: { node: 0, path: "weights" } }] },
                {
                    samplers: [{ input: 2, output: 4 }],
                    channels: [{ sampler: 0, target: { path: "pointer", extensions: { KHR_animation_pointer: { pointer: "/nodes/0/weights/1" } } } }],
                },
            ],
            accessors: [
                { bufferView: 0, componentType: 5126, count: 3, type: AccessorType.VEC3, min: [0, 0, 0], max: [1, 1, 0] },
                { bufferView: 1, componentType: 5126, count: 3, type: AccessorType.VEC3 },
                { bufferView: 2, componentType: 5126, count: 2, type: AccessorType.SCALAR, min: [0], max: [1] },
                { bufferView: 3, componentType: 5126, count: 6, type: AccessorType.SCALAR },
                { bufferView: 4, componentType: 5126, count: 2, type: AccessorType.SCALAR },
            ],
            bufferViews,
            buffers: [{ byteLength: bytes.length, uri: `data:application/octet-stream;base64,${btoa(binary)}` }],
        } as IGLTF;
    }

    for (const elementFirst of [false, true]) {
        it(`aggregates whole-array and element weight targets into one vector (element first: ${elementFirst})`, async () => {
            const loader = new GLTFFileLoader();
            const data = (await loader.directLoad(scene, JSON.stringify(createWeightsAsset(elementFirst)))) as IGLTFLoaderData;
            const result = await loader.importMeshAsync(null, scene, data, "");

            const controller = KHR_character_expression.GetController(result.meshes[0])!;
            controller.setDriver("whole", 1);
            controller.setDriver("element", 1);
            controller.update();

            // Example from the KHR_character_expression_morphtarget specification.
            const manager = result.meshes.find((mesh) => mesh.morphTargetManager)!.morphTargetManager!;
            expect([0, 1, 2].map((i) => manager.getTarget(i).influence)).toEqual([0.5, 0.75, 0.5].map((v) => expect.closeTo(v)));
        });
    }
});
