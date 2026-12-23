//! The .lapis syntax tree. Every node that can be the subject of an
//! error carries the [`Span`] (line and column) where it starts.

use std::fmt;

/// 1-based line and column in the source file.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Span {
    pub line: usize,
    pub col: usize,
}

impl fmt::Display for Span {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.line, self.col)
    }
}

/// Doc comments from the file header (`//@laplace`, `//@brief`, `//@param`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Docs {
    pub laplace: bool,
    pub brief: Option<String>,
    pub params: Vec<(String, String)>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct KernelFile {
    pub docs: Docs,
    pub name: String,
    pub span: Span,
    pub tuning: Vec<Decl>,
    pub state: Vec<Decl>,
    pub init: Option<Block>,
    pub functions: Vec<FunDef>,
    /// `None` only if the file has no `step` block (a check error).
    pub step: Option<Block>,
    /// Sections in source order, for duplicate/ordering errors.
    pub sections: Vec<(Section, Span)>,
    /// `false` for a file of shared functions only (A5): no kernel, and
    /// `name`, `span` and the sections are empty.
    pub has_kernel: bool,
    /// This file's top-level `functions { }` (A5), shared with every
    /// kernel in its package. Each has `origin` set to this file.
    pub shared: Vec<FunDef>,
    /// `kernel name uses population { ... }` (extensions C2, E7).
    pub uses_population: bool,
    /// `kernel name : jax uses batches { ... }` (JAX step 9).
    pub uses_batches: bool,
    /// `kernel name : jax { ... }` (JAX step 1): the word after the colon
    /// and where it is written. The checker accepts only `jax`.
    pub backend: Option<(String, Span)>,
    /// `: jax(float32)`: the word in parentheses and where it is written.
    pub backend_option: Option<(String, Span)>,
    /// S2: the file's `library { import ... }`, in source order.
    pub imports: Vec<Import>,
}

/// S2: `import name` or `import name@1.2.0` in a `.lapis` file's
/// `library { }`. `pkg::f(...)` calls in the file name these packages.
#[derive(Clone, Debug, PartialEq)]
pub struct Import {
    pub name: String,
    /// `@1.2.0`: an assertion that the lock pins exactly this (S5).
    pub version: Option<String>,
    pub span: Span,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Section {
    Tuning,
    State,
    Init,
    Functions,
    Step,
}

impl Section {
    pub fn name(self) -> &'static str {
        match self {
            Section::Tuning => "tuning",
            Section::State => "state",
            Section::Init => "init",
            Section::Functions => "functions",
            Section::Step => "step",
        }
    }
}

/// A declared type. Sizes are `None` in function signatures (unsized, as
/// in Stan) and `Some` in declarations.
#[derive(Clone, Debug, PartialEq)]
pub enum TypeExpr {
    Void,
    Int,
    Real,
    Vector(Option<Box<Expr>>),
    Matrix(Option<(Box<Expr>, Box<Expr>)>),
    Tuple(Vec<TypeExpr>),
    /// `array[] T` (E4): growable, one index. Bounds on a declaration
    /// apply to every element. The size is the declared capacity,
    /// `array[<= N] T` (JAX step 0), or (S8) the exact length,
    /// `array[N] T`: always `None` in a function signature, where every
    /// array is `array[] T`.
    Array(Box<TypeExpr>, Option<ArraySize>),
}

/// The size an array declaration gives: `array[<= N]` (a capacity) or
/// `array[N]` (S8: exactly `N` elements, from the declaration on; it
/// cannot grow). Fixedness belongs to the declaration, not to the type:
/// a function's `array[] T` accepts both.
#[derive(Clone, Debug, PartialEq)]
pub struct ArraySize {
    pub expr: Box<Expr>,
    pub fixed: bool,
}

impl ArraySize {
    pub fn capacity(e: Expr) -> Self {
        ArraySize {
            expr: Box::new(e),
            fixed: false,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Bounds {
    pub lower: Option<Expr>,
    pub upper: Option<Expr>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AdaptTag {
    /// `step_size` or `metric` (checked in 2.2).
    pub name: String,
    pub args: Vec<(String, Expr)>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Decl {
    pub ty: TypeExpr,
    pub bounds: Bounds,
    pub name: String,
    pub init: Option<Expr>,
    pub adapt: Option<AdaptTag>,
    /// `@warmup` (E4): where it is written.
    pub warmup: Option<Span>,
    pub span: Span,
}

/// S13: what a target's parameter declares beyond `<lower, upper>`.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum Constraint {
    #[default]
    None,
    /// `<offset=..., multiplier=...>`, either or both.
    Affine {
        offset: Option<Expr>,
        multiplier: Option<Expr>,
    },
    Simplex,
    Ordered,
    PositiveOrdered,
    CholeskyFactorCorr,
}

/// A declaration in a `.lapsampler`'s `target { }`. `decl.ty` is the plain
/// type the value has: a vector for `simplex[K]`, a K x K matrix for
/// `cholesky_factor_corr[K]`.
#[derive(Clone, Debug, PartialEq)]
pub struct TargetDecl {
    pub decl: Decl,
    pub constraint: Constraint,
}

#[derive(Clone, Debug, PartialEq)]
pub struct FunDef {
    pub ret: TypeExpr,
    pub name: String,
    pub params: Vec<(TypeExpr, String)>,
    pub body: Block,
    pub span: Span,
    /// A5: the file a package-level shared function is defined in (its
    /// `span` is in that file); `None` for a kernel's own function.
    pub origin: Option<String>,
    /// S3: written `pub`. Only a package-level shared function may be; a
    /// package exports exactly its `pub` functions.
    pub public: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Block {
    pub stmts: Vec<Stmt>,
    pub span: Span,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AssignOp {
    Set,
    Add,
    Sub,
    Mul,
    Div,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LValue {
    pub name: String,
    /// `x[i, j] = ...`: plain indices only. Empty when `slice` is set.
    pub index: Vec<Expr>,
    /// S7: `x[a:b] = ...`, `m[:, j] = ...`: the brackets hold a range.
    /// `None` for a plain index (then `index` holds it) or none.
    pub slice: Option<Vec<Idx>>,
    pub span: Span,
}

impl LValue {
    pub fn plain(name: impl Into<String>, span: Span) -> Self {
        LValue {
            name: name.into(),
            index: vec![],
            slice: None,
            span,
        }
    }
}

/// S7: one position in brackets that hold a range: `i`, or `a:b` with
/// either end left out (`a:`, `:b`, `:`). Bounds are inclusive and
/// 1-based, as in Stan.
#[derive(Clone, Debug, PartialEq)]
pub enum Idx {
    At(Expr),
    Range(Option<Expr>, Option<Expr>),
}

impl Idx {
    pub fn exprs(&self) -> impl Iterator<Item = &Expr> {
        let (a, b, c) = match self {
            Idx::At(e) => (Some(e), None, None),
            Idx::Range(lo, hi) => (None, lo.as_ref(), hi.as_ref()),
        };
        a.into_iter().chain(b).chain(c)
    }
    pub fn exprs_mut(&mut self) -> Vec<&mut Expr> {
        match self {
            Idx::At(e) => vec![e],
            Idx::Range(lo, hi) => lo.iter_mut().chain(hi.iter_mut()).collect(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum DestructTarget {
    /// `(real a, ...)`: declares a new variable.
    Declare(TypeExpr, String, Span),
    /// `(a, ...)`: assigns an existing one.
    Existing(String, Span),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Stmt {
    Decl(Decl),
    Assign {
        target: LValue,
        op: AssignOp,
        value: Expr,
        span: Span,
    },
    Destructure {
        targets: Vec<DestructTarget>,
        value: Expr,
        span: Span,
    },
    If {
        cond: Expr,
        then: Box<Stmt>,
        els: Option<Box<Stmt>>,
        span: Span,
    },
    For {
        var: String,
        lo: Expr,
        hi: Expr,
        body: Box<Stmt>,
        span: Span,
    },
    While {
        cond: Expr,
        body: Box<Stmt>,
        span: Span,
    },
    Return(Option<Expr>, Span),
    /// `break;`: leaves the innermost enclosing loop.
    Break(Span),
    /// `continue;`: starts the next iteration of the innermost enclosing loop.
    Continue(Span),
    Block(Block),
    Expr(Expr),
}

impl Stmt {
    pub fn span(&self) -> Span {
        match self {
            Stmt::Decl(d) => d.span,
            Stmt::Assign { span, .. }
            | Stmt::Destructure { span, .. }
            | Stmt::If { span, .. }
            | Stmt::For { span, .. }
            | Stmt::While { span, .. }
            | Stmt::Return(_, span)
            | Stmt::Break(span)
            | Stmt::Continue(span) => *span,
            Stmt::Block(b) => b.span,
            Stmt::Expr(e) => e.span,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinOp {
    Or,
    And,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Add,
    Sub,
    Mul,
    Div,
    ElMul,
    ElDiv,
    Mod,
    Pow,
    /// S6: `%/%`, integer division (truncating, the same as int `/`).
    IntDiv,
    /// S6: `.^`, elementwise power.
    ElPow,
    /// S6: `A \ b`, `mdivide_left(A, b)`.
    LDiv,
}

impl BinOp {
    pub fn symbol(self) -> &'static str {
        match self {
            BinOp::Or => "||",
            BinOp::And => "&&",
            BinOp::Eq => "==",
            BinOp::Ne => "!=",
            BinOp::Lt => "<",
            BinOp::Le => "<=",
            BinOp::Gt => ">",
            BinOp::Ge => ">=",
            BinOp::Add => "+",
            BinOp::Sub => "-",
            BinOp::Mul => "*",
            BinOp::Div => "/",
            BinOp::ElMul => ".*",
            BinOp::ElDiv => "./",
            BinOp::Mod => "%",
            BinOp::Pow => "^",
            BinOp::IntDiv => "%/%",
            BinOp::ElPow => ".^",
            BinOp::LDiv => "\\",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnOp {
    Neg,
    Not,
    /// S6: postfix `'` on a matrix.
    Transpose,
}

impl UnOp {
    pub fn symbol(self) -> &'static str {
        match self {
            UnOp::Neg => "-",
            UnOp::Not => "!",
            UnOp::Transpose => "'",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum ExprKind {
    Int(i64),
    Real(f64),
    /// `"name"` (E3): only a statistic's name, in `stat()` and `@adapt`.
    Str(String),
    Var(String),
    /// `f(a, b)`, or `f(a | b, c)` with `conditional = true` (Stan's
    /// density-call syntax; the bar is a separator like a comma).
    Call {
        name: String,
        args: Vec<Expr>,
        conditional: bool,
    },
    Binary(BinOp, Box<Expr>, Box<Expr>),
    Unary(UnOp, Box<Expr>),
    Index(Box<Expr>, Vec<Expr>),
    /// S7: `v[a:b]`, `m[:, j]`, `a[i, 2:3]`: brackets with at least one
    /// range (otherwise the expression is an `Index`).
    Slice(Box<Expr>, Vec<Idx>),
    /// S6: `c ? a : b`.
    Cond(Box<Expr>, Box<Expr>, Box<Expr>),
    /// `t.1` (1-based, as in Stan).
    TupleIndex(Box<Expr>, usize),
    /// `(a, b, ...)`, two or more elements.
    Tuple(Vec<Expr>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Expr {
    pub kind: ExprKind,
    pub span: Span,
}

impl Expr {
    /// The expressions directly inside this one, in evaluation order.
    pub fn children(&self) -> Vec<&Expr> {
        match &self.kind {
            ExprKind::Int(_) | ExprKind::Real(_) | ExprKind::Str(_) | ExprKind::Var(_) => vec![],
            ExprKind::Call { args, .. } | ExprKind::Tuple(args) => args.iter().collect(),
            ExprKind::Binary(_, a, b) => vec![a, b],
            ExprKind::Unary(_, a) | ExprKind::TupleIndex(a, _) => vec![a],
            ExprKind::Index(a, idx) => std::iter::once(a.as_ref()).chain(idx).collect(),
            ExprKind::Slice(a, idx) => std::iter::once(a.as_ref())
                .chain(idx.iter().flat_map(Idx::exprs))
                .collect(),
            ExprKind::Cond(c, a, b) => vec![c, a, b],
        }
    }

    pub fn children_mut(&mut self) -> Vec<&mut Expr> {
        match &mut self.kind {
            ExprKind::Int(_) | ExprKind::Real(_) | ExprKind::Str(_) | ExprKind::Var(_) => vec![],
            ExprKind::Call { args, .. } | ExprKind::Tuple(args) => args.iter_mut().collect(),
            ExprKind::Binary(_, a, b) => vec![a, b],
            ExprKind::Unary(_, a) | ExprKind::TupleIndex(a, _) => vec![a],
            ExprKind::Index(a, idx) => std::iter::once(a.as_mut()).chain(idx).collect(),
            ExprKind::Slice(a, idx) => std::iter::once(a.as_mut())
                .chain(idx.iter_mut().flat_map(Idx::exprs_mut))
                .collect(),
            ExprKind::Cond(c, a, b) => vec![c, a, b],
        }
    }
}

impl LValue {
    /// Every expression in the brackets, in source order.
    pub fn exprs(&self) -> Vec<&Expr> {
        match &self.slice {
            Some(s) => s.iter().flat_map(Idx::exprs).collect(),
            None => self.index.iter().collect(),
        }
    }

    pub fn exprs_mut(&mut self) -> Vec<&mut Expr> {
        match &mut self.slice {
            Some(s) => s.iter_mut().flat_map(Idx::exprs_mut).collect(),
            None => self.index.iter_mut().collect(),
        }
    }
}
