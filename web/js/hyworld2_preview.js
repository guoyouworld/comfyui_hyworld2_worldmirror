import { app } from "../../scripts/app.js";

function isTargetNode(nodeData) {
  const n = nodeData?.name || "";
  return n === "HYWorld2ThreeJSPreview" || n === "HYWorld2 ThreeJS Preview";
}

function joinUrl(u) {
  if (!u) return "";
  if (u.startsWith("http://") || u.startsWith("https://")) return u;
  if (u.startsWith("/")) return `${window.location.origin}${u}`;
  return `${window.location.origin}/${u}`;
}

app.registerExtension({
  name: "hyworld2.threejs.preview.embed",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (!isTargetNode(nodeData)) return;

    const onNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = onNodeCreated ? onNodeCreated.apply(this, arguments) : undefined;

      this.__hyworld2PreviewUrl = "";
      this.__hyworld2PreviewEl = document.createElement("iframe");
      this.__hyworld2PreviewEl.style.width = "100%";
      this.__hyworld2PreviewEl.style.height = "360px";
      this.__hyworld2PreviewEl.style.border = "1px solid rgba(255,255,255,0.2)";
      this.__hyworld2PreviewEl.style.borderRadius = "8px";
      this.__hyworld2PreviewEl.style.background = "#111";
      this.__hyworld2PreviewEl.src = "about:blank";
      this.__hyworld2PreviewEl.loading = "lazy";

      if (this.addDOMWidget) {
        this.__hyworld2PreviewWidget = this.addDOMWidget(
          "three_preview",
          "three_preview",
          this.__hyworld2PreviewEl,
          {
            serialize: false,
            hideOnZoom: false,
            getValue: () => this.__hyworld2PreviewUrl || "",
            setValue: (v) => {
              this.__hyworld2PreviewUrl = v || "";
              this.__hyworld2PreviewEl.src = this.__hyworld2PreviewUrl || "about:blank";
            },
          }
        );
      }

      this.addWidget("button", "Open Preview In New Tab", null, () => {
        if (this.__hyworld2PreviewUrl) {
          window.open(this.__hyworld2PreviewUrl, "_blank");
        }
      });

      this.setSize([Math.max(this.size?.[0] || 420, 420), Math.max(this.size?.[1] || 640, 640)]);
      return r;
    };

    const onExecuted = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (message) {
      if (onExecuted) onExecuted.apply(this, arguments);
      const url = message?.preview_url?.[0];
      if (!url) return;
      const full = joinUrl(url);
      this.__hyworld2PreviewUrl = full;
      if (this.__hyworld2PreviewEl) {
        this.__hyworld2PreviewEl.src = full;
      }
    };
  },
});
