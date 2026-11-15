import { defineConfig } from "vite";

// Relative base './' ensures static build works seamlessly on both
// https://hl682.github.io/Crucibles_JAXMARL/ and any local port without path hacks.
export default defineConfig({
  base: "./",
  build: {
    target: "es2022",
    outDir: "dist",
    assetsDir: "assets",
    sourcemap: false,
  },
  server: {
    host: "127.0.0.1",
    port: 5173,
  },
});
