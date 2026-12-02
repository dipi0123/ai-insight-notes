// 본문의 $…$, $$…$$ 수식(pymdownx.arithmatex가 \( \), \[ \]로 감싼다)을 MathJax로 그린다.
// \boldsymbol(그리스 문자 굵게, 예: parameter 전체 θ)은 기본 묶음에 없어 boldsymbol 확장을 불러온다.
window.MathJax = {
  loader: { load: ["[tex]/boldsymbol"] },
  tex: {
    packages: { "[+]": ["boldsymbol"] },
    inlineMath: [["\\(", "\\)"]],
    displayMath: [["\\[", "\\]"]],
    processEscapes: true,
    processEnvironments: true
  },
  options: {
    ignoreHtmlClass: ".*|",
    processHtmlClass: "arithmatex"
  }
};

// 페이지를 옮길 때마다(즉시 이동 포함) 수식을 다시 그린다.
// 첫 페이지는 MathJax가 시작하며 직접 그리므로, 아직 준비되지 않았으면 건너뛴다.
document$.subscribe(() => {
  if (!MathJax.startup || !MathJax.startup.output) return;
  MathJax.startup.output.clearCache();
  MathJax.typesetClear();
  MathJax.texReset();
  MathJax.typesetPromise();
});
