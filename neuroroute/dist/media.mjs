export async function prepareAttachment(file) {
  if (file.size > 10 * 1024 * 1024) throw new Error("Choose an image or audio file smaller than 10 MB.");
  if (/^image\/(?:png|jpeg|webp|gif|avif)$/.test(file.type)) {
    const bitmap = await createImageBitmap(file);
    try {
      const canvas = document.createElement("canvas");
      canvas.width = 36;
      canvas.height = 36;
      const context = canvas.getContext("2d", { willReadFrequently: true });
      context.drawImage(bitmap, 0, 0, 36, 36);
      const { data } = context.getImageData(0, 0, 36, 36);
      const rgb = [];
      for (let index = 0; index < data.length; index += 4) {
        if (data[index + 3] >= 128) rgb.push([data[index], data[index + 1], data[index + 2]]);
      }
      return { type: "image", width: bitmap.width, height: bitmap.height, rgb, name: file.name };
    } finally {
      bitmap.close();
    }
  }
  if (/^audio\//.test(file.type) || /\.(wav|mp3|ogg|m4a|aac|flac)$/i.test(file.name)) {
    const context = new AudioContext();
    try {
      const audio = await context.decodeAudioData(await file.arrayBuffer());
      const data = audio.getChannelData(0);
      return { type: "audio", sampleRate: audio.sampleRate, duration: audio.duration,
        samples: data.slice(0, 3 * audio.sampleRate), name: file.name };
    } finally {
      await context.close();
    }
  }
  throw new Error("Use PNG, JPEG, WebP, GIF, AVIF, or a browser-supported audio format.");
}

export async function loadSample(type) {
  const file = type === "image" ? "blue-sample.png" : "tone-sample.wav";
  const response = await fetch(new URL(`./assets/${file}`, import.meta.url));
  if (!response.ok) throw new Error("The sample attachment could not be loaded.");
  const blob = await response.blob();
  return prepareAttachment(new File([blob], file, { type: blob.type }));
}
