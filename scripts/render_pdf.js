// Render report/report.html to a PDF with headless Chromium: node scripts/render_pdf.js report/report.html CMPE_258_HW3_Report.pdf
const { chromium } = require('playwright');
const path = require('path');
(async () => {
  const b = await chromium.launch();
  const p = await b.newPage();
  await p.goto('file://' + path.resolve(process.argv[2]), { waitUntil: 'networkidle' });
  await p.pdf({ path: process.argv[3], format: 'Letter', printBackground: true, preferCSSPageSize: true,
                displayHeaderFooter: true, headerTemplate: '<div></div>',
                footerTemplate: '<div style="width:100%;text-align:center;font-size:8px;color:#777;font-family:Carlito,sans-serif"><span class="pageNumber"></span> / <span class="totalPages"></span></div>' });
  await b.close();
})();
