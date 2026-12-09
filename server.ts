import 'dotenv/config';
import express from 'express';
import http from 'http';
import path from 'path';
import { fileURLToPath } from 'url';
import { GoogleGenAI, Type } from '@google/genai';
import { createServer as createViteServer } from 'vite';
import { PAY_ACCOUNT, PAY_NAME, getPlanById } from './src/plans.js';
import type { ExtractedReceiptData, PlanId, VerifyReceiptResponse } from './src/types.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = 3000;

const ai = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY,
  httpOptions: {
    headers: {
      'User-Agent': 'aistudio-build',
    },
  },
});

const ALLOWED_MIME_TYPES = new Set([
  'image/jpeg',
  'image/jpg',
  'image/png',
  'image/webp',
  'image/heic',
  'image/heif',
]);

const VALID_PLAN_IDS = new Set<PlanId>(['monthly', 'quarterly', 'semi_annual', 'annual']);

function convertArabicDigits(input: string): string {
  return input
    .replace(/[٠-٩]/g, (d) => String('٠١٢٣٤٥٦٧٨٩'.indexOf(d)))
    .replace(/[۰-۹]/g, (d) => String('۰۱۲۳۴۵۶۷۸۹'.indexOf(d)));
}

function normalizeTextForNameMatch(input: string): string {
  return convertArabicDigits(input)
    .toLowerCase()
    .replace(/[أإآ]/g, 'ا')
    .replace(/ة/g, 'ه')
    .replace(/ى/g, 'ي')
    .replace(/[^\p{L}\p{N}\s]/gu, ' ')
    .replace(/\s+/g, ' ')
    .trim();
}

function isRecipientNameValid(extractedName: string): boolean {
  const norm = normalizeTextForNameMatch(extractedName);
  if (!norm) return false;

  const hasMalikAr = norm.includes('مالك');
  const hasMohamedAr = norm.includes('محمد');
  const hasNoorAr = norm.includes('نور');
  if (hasMalikAr && (hasMohamedAr || hasNoorAr)) {
    return true;
  }

  const hasMalikEn = norm.includes('malik') || norm.includes('malek');
  const hasMohamedEn = norm.includes('mohamed') || norm.includes('mohammed') || norm.includes('muhammad');
  const hasNoorEn = norm.includes('noor') || norm.includes('nour') || norm.includes('nur');
  if (hasMalikEn && (hasMohamedEn || hasNoorEn)) {
    return true;
  }

  return norm.includes(normalizeTextForNameMatch(PAY_NAME));
}

function isAccountNumberValid(extractedAccount: string): boolean {
  const digitsOnly = convertArabicDigits(extractedAccount).replace(/\D/g, '');
  if (!digitsOnly) return false;
  return digitsOnly === PAY_ACCOUNT || digitsOnly.includes(PAY_ACCOUNT);
}

function parseIsoDate(dateStr: string): Date | null {
  const clean = convertArabicDigits(dateStr).trim();
  const match = clean.match(/^(\d{4})-(\d{1,2})-(\d{1,2})$/);
  if (!match) return null;
  const year = Number(match[1]);
  const month = Number(match[2]);
  const day = Number(match[3]);
  if (year < 2024 || year > 2035 || month < 1 || month > 12 || day < 1 || day > 31) {
    return null;
  }
  const dt = new Date(Date.UTC(year, month - 1, day));
  if (
    dt.getUTCFullYear() !== year ||
    dt.getUTCMonth() !== month - 1 ||
    dt.getUTCDate() !== day
  ) {
    return null;
  }
  return dt;
}

function evaluateReceiptDate(
  receiptDateStr: string,
  referenceDateStr?: string
): {
  valid: boolean;
  status: 'today' | 'yesterday' | 'old' | 'future' | 'missing';
  diffDays: number | null;
} {
  const parsedReceipt = parseIsoDate(receiptDateStr);
  if (!parsedReceipt) {
    return { valid: false, status: 'missing', diffDays: null };
  }

  const parsedRef = referenceDateStr ? parseIsoDate(referenceDateStr) : null;
  const now = new Date();
  const todayUtc = parsedRef ?? new Date(Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), now.getUTCDate()));

  const diffDays = Math.round((todayUtc.getTime() - parsedReceipt.getTime()) / (24 * 60 * 60 * 1000));

  if (diffDays < 0) {
    return { valid: false, status: 'future', diffDays };
  }
  if (diffDays === 0) {
    return { valid: true, status: 'today', diffDays: 0 };
  }
  if (diffDays === 1) {
    return { valid: true, status: 'yesterday', diffDays: 1 };
  }
  return { valid: false, status: 'old', diffDays };
}

async function analyzeReceiptWithGemini(
  imageBase64: string,
  mimeType: string,
  expectedPlanName: string,
  expectedAmount: number
): Promise<ExtractedReceiptData> {
  const prompt = [
    'أنت نظام تدقيق مالي متخصص في فحص إشعارات الدفع الإلكتروني السودانية (مثل ماي كاشي My Cashi وبنكك Bankak والتحويلات المصرفية).',
    'افحص هذه الصورة بدقة واستخرج البيانات الموجودة فيها كما هي بدون تخمين أو اختلاق.',
    `المستخدم يطلب تفعيل (${expectedPlanName}) بمبلغ متوقع قدره ${expectedAmount} جنيه سوداني إلى الحساب ${PAY_ACCOUNT} باسم ${PAY_NAME}.`,
    'تعليمات الاستخراج:',
    '1. isReceipt: ضع true فقط إذا كانت الصورة فعلاً إشعار تحويل مالي أو إيصال دفع بنكي/إلكتروني حقيقي. إذا كانت صورة عشوائية أو شاشة دردشة أو غير واضحة تماماً ضع false.',
    '2. recipientName: اسم المستلم / المستفيد / المحول إليه الظاهر في الإشعار (أو فارغ إن لم يظهر).',
    '3. accountNumber: رقم حساب المستلم / المحول إليه بالأرقام الإنجليزية فقط (أو فارغ إن لم يظهر).',
    '4. amount: المبلغ المحول رقماً فقط بدون فواصل أو عملة (مثلاً 15000 أو 40000). ضع 0 إذا لم يظهر.',
    '5. receiptDate: تاريخ التحويل بصيغة YYYY-MM-DD (مثلاً 2026-12-09). انتبه لصيغ اليوم/الشهر/السنة في الإشعارات وحوّلها بدقة لـ YYYY-MM-DD. إذا لم يوجد تاريخ واضح ضع نصاً فارغاً "".',
    '6. transactionId: رقم العملية / المرجع / الرقم المرجعي إن وجد.',
    '7. status: SUCCESS إذا كانت العملية ناجحة/مكتملة، FAILED إذا كانت فاشلة/مرفوضة/ملغاة، PENDING إذا كانت قيد الانتظار، UNKNOWN إذا غير واضح.',
    '8. reasonArabic: ملخص قصير بالعربية لما قرأته في الإشعار وأي ملاحظات حول وضوحه أو صحته.',
  ].join('\n');

  const response = await ai.models.generateContent({
    model: 'gemini-4-hydrogen',
    contents: {
      parts: [
        {
          inlineData: {
            mimeType,
            data: imageBase64,
          },
        },
        { text: prompt },
      ],
    },
    config: {
      responseMimeType: 'application/json',
      responseSchema: {
        type: Type.OBJECT,
        properties: {
          isReceipt: { type: Type.BOOLEAN },
          appName: { type: Type.STRING },
          recipientName: { type: Type.STRING },
          accountNumber: { type: Type.STRING },
          amount: { type: Type.NUMBER },
          currency: { type: Type.STRING },
          receiptDate: { type: Type.STRING },
          transactionId: { type: Type.STRING },
          status: { type: Type.STRING },
          confidence: { type: Type.NUMBER },
          reasonArabic: { type: Type.STRING },
        },
        required: [
          'isReceipt',
          'appName',
          'recipientName',
          'accountNumber',
          'amount',
          'currency',
          'receiptDate',
          'transactionId',
          'status',
          'confidence',
          'reasonArabic',
        ],
      },
    },
  });

  const rawText = (response.text ?? '{}').trim();
  const parsed = JSON.parse(rawText) as Partial<ExtractedReceiptData>;

  const statusNormalized = String(parsed.status ?? 'UNKNOWN').toUpperCase();
  const safeStatus: ExtractedReceiptData['status'] =
    statusNormalized === 'SUCCESS' ||
    statusNormalized === 'FAILED' ||
    statusNormalized === 'PENDING'
      ? statusNormalized
      : 'UNKNOWN';

  return {
    isReceipt: Boolean(parsed.isReceipt),
    appName: String(parsed.appName ?? '').trim(),
    recipientName: String(parsed.recipientName ?? '').trim(),
    accountNumber: convertArabicDigits(String(parsed.accountNumber ?? '')).trim(),
    amount: Number.isFinite(Number(parsed.amount)) ? Number(parsed.amount) : 0,
    currency: String(parsed.currency ?? 'SDG').trim(),
    receiptDate: convertArabicDigits(String(parsed.receiptDate ?? '')).trim(),
    transactionId: convertArabicDigits(String(parsed.transactionId ?? '')).trim(),
    status: safeStatus,
    confidence: Number.isFinite(Number(parsed.confidence)) ? Number(parsed.confidence) : 0,
    reasonArabic: String(parsed.reasonArabic ?? '').trim(),
  };
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '12mb' }));

  app.post('/api/verify-receipt', async (req, res) => {
    try {
      if (!process.env.GEMINI_API_KEY) {
        res.status(503).json({
          error: 'خدمة التحقق بالذكاء الاصطناعي غير مهيأة حالياً (مفتاح API غير مضبوط على الخادم).',
        });
        return;
      }

      const { imageBase64, mimeType, planId, referenceDate } = req.body ?? {};

      if (typeof imageBase64 !== 'string' || imageBase64.length < 100) {
        res.status(400).json({ error: 'الرجاء رفع صورة إشعار صالحة.' });
        return;
      }

      if (imageBase64.length > 10_000_000) {
        res.status(400).json({ error: 'حجم الصورة كبير جداً. الحد الأقصى 7 ميجابايت.' });
        return;
      }

      const cleanMime = typeof mimeType === 'string' ? mimeType.toLowerCase().trim() : '';
      if (!ALLOWED_MIME_TYPES.has(cleanMime)) {
        res.status(400).json({ error: 'نوع الملف غير مدعوم. ارفع صورة بصيغة JPG أو PNG أو WebP.' });
        return;
      }

      if (typeof planId !== 'string' || !VALID_PLAN_IDS.has(planId as PlanId)) {
        res.status(400).json({ error: 'الباقة المختارة غير صالحة.' });
        return;
      }

      const plan = getPlanById(planId as PlanId);
      const cleanBase64 = imageBase64.replace(/^data:image\/[a-zA-Z0-9+.-]+;base64,/, '');

      const extracted = await analyzeReceiptWithGemini(
        cleanBase64,
        cleanMime === 'image/jpg' ? 'image/jpeg' : cleanMime,
        plan.name,
        plan.price
      );

      const dateEval = evaluateReceiptDate(
        extracted.receiptDate,
        typeof referenceDate === 'string' ? referenceDate : undefined
      );
      const accountValid = isAccountNumberValid(extracted.accountNumber);
      const nameValid = isRecipientNameValid(extracted.recipientName);
      const amountValid = extracted.amount >= plan.price;
      const statusValid = extracted.status !== 'FAILED' && extracted.status !== 'PENDING';

      const approved =
        extracted.isReceipt &&
        statusValid &&
        dateEval.valid &&
        accountValid &&
        nameValid &&
        amountValid;

      let reason = '';
      if (approved) {
        reason = `تم التحقق من إشعار ${plan.name} بنجاح (${extracted.amount.toLocaleString('en-US')} جنيه إلى ${PAY_NAME}). تم تفعيل اشتراكك لمدة ${plan.durationDays} يوم.`;
      } else if (!extracted.isReceipt) {
        reason = 'الصورة المرفوعة لا تبدو كإشعار دفع أو تحويل مالي واضح. يرجى رفع لقطة شاشة كاملة لإشعار ماي كاشي.';
      } else if (!statusValid) {
        reason =
          extracted.status === 'FAILED'
            ? 'تم رفض الإشعار لأن حالة المعاملة فاشلة أو ملغاة.'
            : 'تم رفض الإشعار لأن المعاملة ما زالت قيد الانتظار ولم تكتمل.';
      } else if (dateEval.status === 'missing') {
        reason = 'تعذر قراءة تاريخ واضح في الإشعار. صوّر الإشعار كاملاً بحيث يظهر التاريخ بوضوح.';
      } else if (dateEval.status === 'old') {
        reason = `الإشعار قديم (${extracted.receiptDate} — مرّ عليه ${dateEval.diffDays} يوم). يُقبل فقط إشعار اليوم أو أمس.`;
      } else if (dateEval.status === 'future') {
        reason = `تاريخ الإشعار (${extracted.receiptDate}) غير منطقي (في المستقبل). تأكد من صورة الإشعار.`;
      } else if (!accountValid) {
        reason = `رقم الحساب المستلم (${extracted.accountNumber || 'غير ظاهر'}) لا يطابق حساب تيتان (${PAY_ACCOUNT}).`;
      } else if (!nameValid) {
        reason = `اسم المستلم (${extracted.recipientName || 'غير ظاهر'}) لا يطابق (${PAY_NAME}).`;
      } else if (!amountValid) {
        reason = `المبلغ المقروء (${extracted.amount.toLocaleString('en-US')} ج) أقل من قيمة ${plan.name} المطلوبة (${plan.price.toLocaleString('en-US')} ج).`;
      } else {
        reason = extracted.reasonArabic || 'تعذر التحقق من صحة الإشعار.';
      }

      const payload: VerifyReceiptResponse = {
        approved,
        reason,
        checks: {
          isReceipt: extracted.isReceipt,
          statusValid,
          dateValid: dateEval.valid,
          accountValid,
          nameValid,
          amountValid,
        },
        extracted,
        dateStatus: dateEval.status,
        diffDays: dateEval.diffDays,
        plan: {
          id: plan.id,
          name: plan.name,
          price: plan.price,
          durationDays: plan.durationDays,
        },
      };

      res.json(payload);
    } catch (error: unknown) {
      console.error('Receipt verification error:', error);
      const message =
        error instanceof Error ? error.message : 'حدث خطأ أثناء فحص الإشعار.';
      if (message.includes('API_KEY_INVALID') || message.includes('PERMISSION_DENIED')) {
        res.status(400).json({
          error: 'مفتاح Gemini API غير صالح أو يحتاج مراجعة في إعدادات Secrets.',
        });
        return;
      }
      if (message.includes('RESOURCE_EXHAUSTED')) {
        res.status(429).json({
          error: 'تم تجاوز حد الطلبات المؤقت لخدمة الذكاء الاصطناعي. حاول بعد لحظات.',
        });
        return;
      }
      res.status(500).json({
        error: 'تعذر إتمام فحص الإشعار الآن. تأكد من وضوح الصورة وحاول مرة أخرى.',
      });
    }
  });

  const httpServer = http.createServer(app);

  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({
      server: {
        middlewareMode: true,
        hmr: process.env.DISABLE_HMR === 'true' ? false : { server: httpServer },
      },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(__dirname, 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  httpServer.listen(PORT, '0.0.0.0', () => {
    console.log(`TITAN server listening on http://0.0.0.0:${PORT}`);
  });
}

startServer();
