/** Camera access for the live views. */

export type Facing = "user" | "environment";

export interface CameraStream {
  stream: MediaStream;
  facing: Facing;
  /** Front cameras are shown mirrored, the way people expect to see themselves. */
  mirror: boolean;
  width: number;
  height: number;
  frameRate: number | null;
}

export class CameraError extends Error {}

/** A phone's rear camera frames a full swing better; on a laptop "environment" falls back to the webcam. */
export function defaultFacing(): Facing {
  const coarse = typeof window !== "undefined" && window.matchMedia("(pointer: coarse)").matches;
  return coarse ? "environment" : "user";
}

export async function openCamera(facing: Facing): Promise<CameraStream> {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new CameraError("This browser has no camera access (it needs HTTPS and a camera).");
  }
  let stream: MediaStream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: false,
      video: {
        facingMode: { ideal: facing },
        width: { ideal: 1280 },
        height: { ideal: 720 },
        // 60 fps halves the time between frames, which matters for a 0.27 s downswing.
        frameRate: { ideal: 60 },
      },
    });
  } catch (err) {
    const name = err instanceof DOMException ? err.name : "";
    if (name === "NotAllowedError") throw new CameraError("Camera permission was denied. Allow it in the address bar and try again.");
    if (name === "NotFoundError") throw new CameraError("No camera was found.");
    throw new CameraError("The camera could not be started.");
  }
  const settings = stream.getVideoTracks()[0]?.getSettings() ?? {};
  // Desktop webcams often report no facingMode; they face the user.
  const actual: Facing = settings.facingMode === "environment" ? "environment" : "user";
  return {
    stream,
    facing: actual,
    mirror: actual === "user",
    width: settings.width ?? 0,
    height: settings.height ?? 0,
    frameRate: settings.frameRate ?? null,
  };
}

export function stopCamera(stream: MediaStream | null): void {
  stream?.getTracks().forEach((t) => t.stop());
}

export async function countCameras(): Promise<number> {
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    return devices.filter((d) => d.kind === "videoinput").length;
  } catch {
    return 0;
  }
}

/** Attach a stream to a video element and wait until it shows frames. */
export async function playStream(video: HTMLVideoElement, stream: MediaStream): Promise<void> {
  video.muted = true;
  video.playsInline = true;
  video.srcObject = stream;
  await video.play();
}
