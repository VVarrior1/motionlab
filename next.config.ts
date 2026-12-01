import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  cacheComponents: true,
  // The route indicator sits over the timeline in development; errors still show without it.
  devIndicators: false,
  partialPrefetching: true,
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;
