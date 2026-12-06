// Types for head3d.js, the drafts' Three.js module kept byte for byte (web/design/drafts/head3d.js).
/* eslint-disable @typescript-eslint/no-explicit-any */
export const TOOLS: any[];
export const VIEW_DIR: any;
export const COLORS: any;
export const MEASURES: any[];
export const DORSUM: any;
export function applyTools(head: any, values: any, out?: any): any;
export function landmarkPoints(head: any, positions: any): any;
export function measure(p: any): any;
export function idealValues(head: any, start: any, band?: string): any;
export function measurer(head: any): any;
export function unitMove(head: any, id: any, i: any): any;
export function loadHead(url: string, opts?: any): Promise<any>;
export function makeMesh(head: any, index?: any): any;
export function setupLook(renderer: any, scene: any, camera: any): any;
export function makeHeroMesh(head: any): any;
export function setupStudio(renderer: any, scene: any, center: any): any;
export function heroFromFlame(head: any): any;
export function loadHeroGLB(url: string): Promise<any>;
export function loadHero(url: string): Promise<any>;
export function renderYaws(url: string, yaws: number[], opts?: { w?: number; h?: number; dist?: number; pitch?: number }): Promise<Record<number, string>>;
export function loadJobHead(jobId: string, designUrl?: string): Promise<any>;
