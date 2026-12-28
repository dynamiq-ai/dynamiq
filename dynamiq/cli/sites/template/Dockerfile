# Dynamiq builds this file for linux/amd64 and runs the image as user 1000, with only /tmp
# writable and no way out to the internet but the calls to connected services.
FROM node:26-alpine AS build
WORKDIR /app
COPY package.json package-lock.json* ./
RUN if [ -f package-lock.json ]; then npm ci --no-audit --no-fund; else npm install --no-audit --no-fund; fi
COPY . .
RUN npm run build && npm prune --omit=dev

FROM node:26-alpine
WORKDIR /app
ENV NODE_ENV=production
COPY --from=build /app/node_modules ./node_modules
COPY --from=build /app/dist ./dist
COPY --from=build /app/package.json ./
USER 1000
EXPOSE 8080
CMD ["node", "dist/server/index.js"]
